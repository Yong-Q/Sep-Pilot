"""Trusted namespace launcher. Never imported/executed by generated plotting code.

Linux x86-64 only. A temporary directory without these OS protections is NOT a
sandbox. The privileged namespace parent alone copies checked PNGs to the host.
"""
import ctypes
import csv
import errno
import hashlib
import json
import io
import os
from pathlib import Path
import resource
import re
import signal
import stat
import subprocess
import sys
import time
import importlib.util


def native_png_output_contract():
    """The trusted worker's actual enforced output bounds; no model override."""
    return {'schema_version':1,'format':'PNG','output_directory':'/output',
        'image_count':{'min':1,'max':8},'width_px':{'min':1,'max':4096},
        'height_px':{'min':1,'max':4096},'image_bytes':{'min':1,'max':16*1024**2},
        'regular_files_only':True,'allowed_suffixes':['.png'],'auxiliary_files_allowed':False}


def native_png_output_contract_sha256():
    return hashlib.sha256(json.dumps(native_png_output_contract(),sort_keys=True,
        separators=(',',':')).encode()).hexdigest()


def native_data_output_contract():
    return {'schema_version':1,'output_directory':'/output','file_count':{'min':1},
        'file_bytes':{'min':0,'max':8*1024**2},'total_bytes_max':16*1024**2,
        'allowed_suffixes':'any','regular_files_only':True,
        'csv_max_rows':50000,'csv_max_columns':128,'scientific_acceptance':False}


def _data_outputs(root,stage,result):
    """Validate bytes after the untrusted child exits; no child verdict is trusted."""
    contract=native_data_output_contract();names=list((root/'output').iterdir());total=0;accepted=[]
    if len(names)<contract['file_count']['min']:
        raise ValueError('sandbox output requires at least one file')
    def unique(pairs):
        result={}
        for key,value in pairs:
            if key in result:raise ValueError('duplicate JSON key')
            result[key]=value
        return result
    def invalid(value):raise ValueError('nonfinite JSON number')
    for path in sorted(names):
        st=path.lstat();suffix=path.suffix.lower()
        if (not path.name or path.name in {'.','..'} or '/' in path.name or '\x00' in path.name
                or not stat.S_ISREG(st.st_mode) or st.st_nlink!=1
                or not 0<=st.st_size<=contract['file_bytes']['max']):raise ValueError('invalid data output file')
        total+=st.st_size
        if total>contract['total_bytes_max']:raise ValueError('data outputs exceed total byte limit')
        raw=path.read_bytes()
        if len(raw)!=st.st_size:raise ValueError('invalid data output bytes')
        observed={'name':path.name,'format':'file','bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
        accepted.append((path,raw,observed))
    target=stage/'rendered';target.mkdir(exist_ok=True)
    for path,raw,_ in accepted:
        with (target/path.name).open('xb') as stream:stream.write(raw)
    result['data_artifacts']=[item for _,_,item in accepted]
    result['output_validation']={'contract':contract,'scientific_acceptance':False}


def validate_png_observation(observed):
    """Validate only parent-observed format/size facts, never scientific claims."""
    contract=native_png_output_contract();issues=[]
    if observed.get('regular')is not True or str(observed.get('suffix','')).lower()not in contract['allowed_suffixes']:
        issues.append('bounded_regular_png_required')
    size=observed.get('bytes')
    if type(size)is not int or not contract['image_bytes']['min']<=size<=contract['image_bytes']['max']:
        issues.append('image_byte_limit')
    if observed.get('format')!='PNG':issues.append('png_format_required')
    for field in ('width_px','height_px'):
        value=observed.get(field)
        if type(value)is not int or not contract[field]['min']<=value<=contract[field]['max']:
            issues.append(field+'_limit')
    return {'passed':not issues,'observed':dict(observed),'allowed':contract,'issues':issues,
        'evidence_class':'native_output_format_observation','scientific_acceptance':False}


def mount(*args):
    # Direct syscall keeps the secure /proc/self/fd anchor in this process;
    # libmount path canonicalization in a fork can lose that anchor.
    libc=ctypes.CDLL(None,use_errno=True)
    libc.mount.argtypes=[ctypes.c_char_p,ctypes.c_char_p,ctypes.c_char_p,ctypes.c_ulong,ctypes.c_void_p]
    libc.mount.restype=ctypes.c_int
    if args[0]=='--make-rprivate':source=None;target=args[1];kind=None;flags=16384|262144;data=None
    elif args[0]=='--bind':source=args[1];target=args[2];kind=None;flags=4096;data=None
    elif args[0]=='-o':
        source=None;target=args[2];kind=None
        options=set(args[1].split(','))
        flags=32|4096|2|4|(1 if 'ro' in options else 0);data=None
    else:
        source=args[-2];target=args[-1];kind=args[1];flags=2|4|(8 if 'noexec' in args[3] else 0);data=','.join(x for x in args[3].split(',') if x.startswith('size='))
    enc=lambda x:None if x is None else os.fsencode(x)
    if libc.mount(enc(source),enc(target),enc(kind),ctypes.c_ulong(flags),enc(data))!=0:
        raise OSError(ctypes.get_errno(),f'namespace mount failed: {source!s} {target!s} {kind!s} {flags!s} {data!s}')


def bind(source,target):
    target.mkdir(parents=True,exist_ok=True)
    mount('--bind',source,target)
    mount('-o','remount,bind,ro,nosuid,nodev',target)

def bind_task_work(source,target):
    """The only host-backed writable workspace, scoped to this attempt."""
    target.mkdir(parents=True,exist_ok=True)
    mount('--bind',source,target)
    mount('-o','remount,bind,nosuid,nodev',target)


def secure_child(root,timeout,ready,mode='plot'):
    os.chroot(root);os.chdir('/output')
    resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
    resource.setrlimit(resource.RLIMIT_CPU,(timeout+1,timeout+2))
    image_limit=native_png_output_contract()['image_bytes']['max']
    resource.setrlimit(resource.RLIMIT_FSIZE,(image_limit,image_limit))
    resource.setrlimit(resource.RLIMIT_NOFILE,(128,128))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    if mode=='data-online':
        # Limit only this child's inherited resource limit; never modify the
        # backend, other processes or the host UID's global limits.
        resource.setrlimit(resource.RLIMIT_NPROC,(16,16))
    libc=ctypes.CDLL(None,use_errno=True)
    for cap in range(64):libc.prctl(24,cap,0,0,0) # PR_CAPBSET_DROP
    class Header(ctypes.Structure):_fields_=[('version',ctypes.c_uint32),('pid',ctypes.c_int)]
    class Data(ctypes.Structure):_fields_=[('effective',ctypes.c_uint32),('permitted',ctypes.c_uint32),('inheritable',ctypes.c_uint32)]
    if libc.capset(ctypes.byref(Header(0x20080522,0)),(Data*2)())!=0:raise OSError('capability removal failed')
    if libc.prctl(38,1,0,0,0)!=0:raise OSError('no_new_privs unavailable')
    # No fork/exec/network/ptrace: one bounded Python process, not an OS shell.
    class Filter(ctypes.Structure):_fields_=[('code',ctypes.c_ushort),('jt',ctypes.c_ubyte),('jf',ctypes.c_ubyte),('k',ctypes.c_uint32)]
    class Program(ctypes.Structure):_fields_=[('len',ctypes.c_ushort),('filter',ctypes.POINTER(Filter))]
    ops=[Filter(0x20,0,0,4),Filter(0x15,1,0,0xc000003e),Filter(0x06,0,0,0x80000000),Filter(0x20,0,0,0),Filter(0x35,0,1,0x40000000),Filter(0x06,0,0,0x80000000)]
    online=mode=='data-online'
    if not online:
        ops.extend([Filter(0x15,0,4,56),Filter(0x20,0,0,16),Filter(0x45,1,0,0x10000),Filter(0x06,0,0,0x50000|errno.EPERM),Filter(0x06,0,0,0x7fff0000)])
    ops.extend([Filter(0x15,0,1,435),Filter(0x06,0,0,0x50000|errno.ENOSYS)])
    blocked=[29,30,31,64,65,66,67,68,69,70,71,220,240,241,242,243,244,245,62,101,155,161,165,166,200,234,272,298,304,308,310,311,321,425,426,427]
    if not online:blocked += [41,53,57,58,59,322]
    for number in blocked:
        ops.extend([Filter(0x15,0,1,number),Filter(0x06,0,0,0x50000|errno.EPERM)])
    ops.append(Filter(0x06,0,0,0x7fff0000));array=(Filter*len(ops))(*ops)
    if libc.prctl(22,2,ctypes.byref(Program(len(ops),array)),0,0)!=0:raise OSError('seccomp unavailable')
    # Host Python already started; remove host paths and close every extra fd.
    sys.path[:]=[p for p in sys.path if p.startswith(sys.prefix+'/')]
    if mode=='data-online':sys.path.insert(0,'/work/dependencies')
    os.write(ready,b'1')
    os.closerange(3,1048576)
    import runpy
    # Importing a generated tool must not create undeclared files in /output.
    sys.dont_write_bytecode = True
    if mode=='plot':
        instrumentation=runpy.run_path('/code/native_plot_audit.py',run_name='__native_plot_audit__')
        with open('/inputs/figure_style.json', encoding='utf-8') as stream:
            style = json.load(stream)
        runpy.run_path('/code/figure_style.py')['apply_style'](style)
        instrumentation['install'](style['png_dpi'], native_png_output_contract()['width_px']['max'])
    # run_path replaces argv[0] only. Launch as a standalone script in the
    # forked child so argparse never sees the worker stage, timeout or mode.
    sys.argv = ['/code/script.py']
    if hasattr(sys, 'orig_argv'):
        sys.orig_argv = [sys.executable, *sys.argv]
    if mode == 'plot':
        runpy.run_path('/code/script.py', run_name='__main__')
        return
    # Syntax diagnostics can echo source text, literal values or file paths.
    # The authorized correction agent already has the exact generated script.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', SyntaxWarning)
        try:
            runpy.run_path('/code/script.py', run_name='__main__')
        except SyntaxError as error:
            kind = 'IndentationError' if isinstance(error, IndentationError) else 'SyntaxError'
            line = error.lineno if type(error.lineno) is int and 0 < error.lineno <= 65536 else 0
            column = error.offset if type(error.offset) is int and 0 < error.offset <= 65536 else 0
            print(f'{kind}: invalid Python at line {line}, column {column}', file=sys.stderr, flush=True)
            os._exit(1)


def main(stage,timeout,mode='plot'):
    if mode not in {'plot','data','data-online'}:raise ValueError('unsupported sandbox output mode')
    global STAGE_FD
    inherited=int(stage.rsplit('/',1)[-1])
    before=os.fstat(inherited)
    STAGE_FD=os.open(os.readlink(stage),os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    after=os.fstat(STAGE_FD)
    if (before.st_dev,before.st_ino)!=(after.st_dev,after.st_ino):raise ValueError('plot stage identity changed')
    os.close(inherited)
    stage=Path(f'/proc/self/fd/{STAGE_FD}');root=stage/'rootfs';root.mkdir()
    mount('--make-rprivate','/')
    os.chdir(root)
    mount('-t','tmpfs','-o','size=96m,nosuid,nodev','tmpfs','.')
    os.chdir(root)
    root=Path('.')
    # A node-local Python can live below /tmp. Mount its parent first so
    # the interpreter remains visible through the read-only bind below.
    for name in ('output','tmp'):
        (root/name).mkdir()
        mount('-t','tmpfs','-o','size=32m,nosuid,nodev,noexec','tmpfs',root/name)
    for path in ['/usr','/lib','/lib64',sys.prefix]:
        if Path(path).exists():bind(path,root/path.lstrip('/'))
    if mode=='data-online' and (root/'usr/bin').is_dir():
        os.symlink('usr/bin',root/'bin')
        if (root/'usr/sbin').is_dir():os.symlink('usr/sbin',root/'sbin')
        # Permit TLS clients to use public system trust anchors without
        # exposing unrelated host /etc configuration or private key paths.
        for ca_dir in ('/etc/ssl/certs','/etc/pki/tls/certs'):
            if Path(ca_dir).is_dir():bind(ca_dir,root/ca_dir.lstrip('/'))
    bind(stage/'inputs',root/'inputs');bind(stage/'code',root/'code')
    if mode=='data-online':
        # The host creates a task-private /work; only the isolated child may
        # write there. A trusted relay gives this network namespace access to
        # the configured proxy without exposing host loopback listeners.
        work_fd=int(os.environ['TASK_SANDBOX_WORK_FD'])
        work_info=os.fstat(work_fd)
        if not stat.S_ISDIR(work_info.st_mode):raise ValueError('invalid task workspace descriptor')
        work_source=os.readlink(f'/proc/self/fd/{work_fd}')
        if not os.path.isabs(work_source) or work_source.endswith(' (deleted)'):
            raise ValueError('invalid task workspace path')
        check_fd=os.open(work_source,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:
            check=os.fstat(check_fd)
            if (check.st_dev,check.st_ino)!=(work_info.st_dev,work_info.st_ino):
                raise ValueError('task workspace changed before mount')
            bind_task_work(work_source,root/'work')
            mounted=os.stat(root/'work')
            if (mounted.st_dev,mounted.st_ino)!=(work_info.st_dev,work_info.st_ino):
                raise ValueError('task workspace changed during mount')
        finally:os.close(check_fd)
        subprocess.run(['/usr/sbin/ip','link','set','lo','up'],check=True,timeout=5,
                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        proxy_path=Path(__file__).with_name('sandbox_task_proxy.py')
        spec=importlib.util.spec_from_file_location('_task_proxy',proxy_path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        socket_name=os.environ['TASK_SANDBOX_PROXY_SOCKET']
        if not re.fullmatch(r'network-proxy-[0-9a-f]{32}\.sock',socket_name):
            raise ValueError('invalid task proxy socket identity')
        proxy_context=module.namespace_proxy_socket('work/'+socket_name)
        namespace_proxy_port=proxy_context.__enter__()
    (root/'dev').mkdir()
    for name in ['null','urandom','zero']:
        (root/'dev'/name).touch();mount('--bind','/dev/'+name,root/'dev'/name)
    # Hide the host and the namespace supervisor even if generated code probes.
    libc=ctypes.CDLL(None);libc.prctl(4,0,0,0,0) # PR_SET_DUMPABLE
    ready_read,ready_write=os.pipe()
    pid=os.fork()
    if pid==0:
        try:
            os.close(ready_read)
            for fd,name in [(1,'stdout.log'),(2,'stderr.log')]:
                target=os.open(stage/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.dup2(target,fd);os.close(target)
            # Never forward API keys or ambient user environment into code.
            os.environ.clear();os.environ.update({'HOME':'/tmp','MPLCONFIGDIR':'/tmp/matplotlib','MPLBACKEND':'Agg','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','LANG':'C.UTF-8','PATH':'/usr/bin'})
            if mode=='data-online':
                endpoint='http://127.0.0.1:'+str(namespace_proxy_port)
                os.environ.update(HOME='/work',PATH=sys.prefix+'/bin:/usr/bin:/bin',
                    PYTHONPATH='/work/dependencies',PYTHONNOUSERSITE='1',
                    TMPDIR='/work/tmp',
                    PIP_CONFIG_FILE='/dev/null',PIP_NO_INPUT='1',PIP_DISABLE_PIP_VERSION_CHECK='1',
                    PIP_CACHE_DIR='/work/pip-cache',PIP_TARGET='/work/dependencies',
                    HTTP_PROXY=endpoint,HTTPS_PROXY=endpoint,
                    ALL_PROXY=endpoint,NO_PROXY='')
            secure_child(str(root),timeout,ready_write,mode)
            sys.stdout.flush();sys.stderr.flush();os._exit(0)
        except BaseException:
            import traceback;traceback.print_exc();sys.stderr.flush();os._exit(1)
    os.close(ready_write)
    end=time.monotonic()+timeout;timed_out=False
    while True:
        done,status=os.waitpid(pid,os.WNOHANG)
        if done:break
        if time.monotonic()>end:
            timed_out=True;os.kill(pid,signal.SIGKILL);_,status=os.waitpid(pid,0);break
        time.sleep(.05)
    if mode=='data-online':
        # This process must be PID 1 of the task's dedicated PID namespace.
        # A script may launch background processes; stop and reap those exact
        # namespace descendants before examining or publishing any outputs.
        if os.getpid()!=1:raise ValueError('online sandbox lacks a dedicated PID namespace')
        try:os.kill(-1,signal.SIGKILL)
        except ProcessLookupError:pass
        deadline=time.monotonic()+3
        while True:
            try:remaining,_=os.waitpid(-1,os.WNOHANG)
            except ChildProcessError:break
            if remaining==0:
                if time.monotonic()>=deadline:raise ValueError('sandbox descendants did not exit')
                time.sleep(.02)
    code=os.waitstatus_to_exitcode(status)
    ready=os.read(ready_read,2)==b'1';os.close(ready_read)
    result={'exit_code':code,'timed_out':timed_out,'images':[],'os_isolated':ready}
    # Runtime observations can be manipulated by generated Python. Retain
    # bounded diagnostics, never consume a child-supplied pass/ok/authority.
    diagnostics=[]
    try:
        with(stage/'stderr.log').open('rb')as stream:
            stream.seek(0,2);size=stream.tell();stream.seek(max(0,size-65536));tail=stream.read(65536).decode('utf-8',errors='replace')
        for line in tail.splitlines():
            if not line.startswith('SEPPILOT_RENDER_DIAGNOSTIC '):continue
            try:
                data=json.loads(line[len('SEPPILOT_RENDER_DIAGNOSTIC '):],parse_constant=lambda _:None)
                if not isinstance(data,dict):continue
                sanitized={k:data[k]for k in('axes','blocking_diagnostics','notes')if k in data}
                sanitized.update(evidence_class='in_process_runtime_advisory',independently_verified=False,scientific_acceptance=False)
                diagnostics.append(sanitized)
            except (ValueError,TypeError):continue
        result['render_diagnostics']=diagnostics[-8:]
    except OSError:pass
    if code==0 and not timed_out:
        if mode in {'data','data-online'}:
            try:_data_outputs(root,stage,result)
            except (OSError,ValueError,UnicodeError,csv.Error,RecursionError) as error:
                result['output_error']=str(error)[:1000]
            print(json.dumps(result),flush=True);return
        from PIL import Image
        names=list((root/'output').iterdir());contract=native_png_output_contract()
        result['output_validation']={'contract':contract,'contract_sha256':native_png_output_contract_sha256(),
            'observed_image_count':len(names),'checked_images':[],'scientific_acceptance':False}
        if not contract['image_count']['min']<=len(names)<=contract['image_count']['max']:
            result['output_error']=f"require {contract['image_count']['min']}..{contract['image_count']['max']} PNG outputs only; observed {len(names)}"
            print(json.dumps(result),flush=True);return
        validated=[]
        try:
            for path in sorted(names):
                s=path.lstat();observed={'name':path.name,'regular':stat.S_ISREG(s.st_mode),
                    'suffix':path.suffix.lower(),'bytes':s.st_size}
                if (observed['regular']is not True or observed['suffix']not in contract['allowed_suffixes']
                        or not contract['image_bytes']['min']<=s.st_size<=contract['image_bytes']['max']):
                    result['output_validation']['checked_images'].append(validate_png_observation(observed))
                    raise ValueError('invalid plot output: only bounded regular PNG permitted; observed '+json.dumps(observed))
                with Image.open(path)as image:
                    observed.update(format=image.format,width_px=image.width,height_px=image.height)
                    checked=validate_png_observation(observed)
                    result['output_validation']['checked_images'].append(checked)
                    if not checked['passed']:
                        raise ValueError(f"PNG dimensions invalid: observed {image.width}x{image.height} px; allowed width {contract['width_px']['min']}..{contract['width_px']['max']}, height {contract['height_px']['min']}..{contract['height_px']['max']}; format {contract['format']}")
                    image.verify()
                validated.append(path)
        except (OSError,ValueError)as error:
            # Isolation succeeded and the child returned. This is a generated
            # output-contract failure, not a missing/unsafe sandbox backend.
            result['output_error']=str(error)[:1000]
            print(json.dumps(result),flush=True);return
        target=stage/'rendered';target.mkdir(exist_ok=True)
        for path in validated:
            raw=path.read_bytes()
            with (target/path.name).open('xb')as out:out.write(raw)
            result['images'].append(path.name)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    try:main(sys.argv[1],int(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else 'plot')
    except BaseException as exc:
        import traceback;traceback.print_exc()
        if isinstance(exc,subprocess.CalledProcessError):print(exc.stderr.decode(errors='replace'),file=sys.stderr)
        print(json.dumps({'sandbox_error':type(exc).__name__}),flush=True);sys.exit(70)
