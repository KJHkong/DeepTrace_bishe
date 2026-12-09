"""One persistent, serial model worker for incompatible model environments."""
import json,os,select,subprocess,time
from pathlib import Path


class ProcessAdapter:
    def __init__(self,config):
        self.config=config;self.closed=False;self.stderr=Path(config['stderr_path']).open('x')
        env=os.environ.copy();env.update(config.get('environment',{}))
        try:
            self.process=subprocess.Popen(config['command'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,env=env,bufsize=0)
            self.buffer=b'';ready=self._read(config.get('startup_timeout',300))
            if ready.get('status')!='READY':raise RuntimeError('Worker did not report READY')
            self.metadata=ready.get('metadata',{})
        except BaseException:
            self.close();raise
    def _read(self,timeout):
        deadline=time.monotonic()+timeout
        while b'\n' not in self.buffer:
            remaining=deadline-time.monotonic()
            if remaining<=0:raise TimeoutError('Worker outcome unknown; do not automatically retry')
            ready,_,_=select.select([self.process.stdout],[],[],remaining)
            if not ready:raise TimeoutError('Worker outcome unknown; do not automatically retry')
            block=os.read(self.process.stdout.fileno(),65536)
            if not block:raise RuntimeError('Worker exited without a response')
            self.buffer+=block
            if len(self.buffer)>16*1024*1024:raise ValueError('Worker response too large')
        line,self.buffer=self.buffer.split(b'\n',1)
        return json.loads(line)
    def score(self,path,frame):
        if self.closed:raise RuntimeError('Closed worker')
        # Only input identity, no GT or prompt payload from the dataset record.
        request=dict(op='SCORE',path=str(Path(path).resolve()),frame_id=frame.get('frame_id'),image_sha256=frame.get('sha256'))
        self.process.stdin.write((json.dumps(request)+'\n').encode());self.process.stdin.flush()
        try:response=self._read(self.config.get('request_timeout',120))
        except BaseException:
            self.close();raise
        if response.get('status')!='VALID':raise RuntimeError('Worker failure: '+str(response.get('error_type','UNKNOWN')))
        return response['result']
    def close(self):
        if self.closed:return
        self.closed=True
        if hasattr(self,'process'):
            if self.process.poll() is None:
                try:self.process.stdin.write(b'{"op":"CLOSE"}\n');self.process.stdin.flush();self.process.wait(timeout=5)
                except (BrokenPipeError,OSError,subprocess.TimeoutExpired):self.process.terminate();self.process.wait(timeout=10)
            self.process.stdin.close();self.process.stdout.close()
        self.stderr.close()
