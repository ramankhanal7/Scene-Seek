"""Bounded parallel HTTP ranges, presented as an ordered byte stream."""
import concurrent.futures
import urllib.request
import time

class RangeReader:
    chunk_size=8*1024**2
    def __init__(self,url,limit,headers):
        self.url,self.limit,self.headers=url,limit,headers
        self.pool=concurrent.futures.ThreadPoolExecutor(max_workers=4)
        self.futures={};self.next_index=0;self.buffer=b'';self.position=0
        self.total=int(headers['Content-Length']);self.etag=headers.get('ETag')
        for i in range(4):self.schedule(i)
    def schedule(self,i):
        if i*self.chunk_size<min(self.total,self.limit):self.futures[i]=self.pool.submit(self.fetch,i)
    def fetch(self,i):
        a=i*self.chunk_size;b=min(a+self.chunk_size,self.total,self.limit)-1
        for attempt in range(3):
            try:
                request=urllib.request.Request(self.url,headers={'Range':f'bytes={a}-{b}'})
                with urllib.request.urlopen(request,timeout=60) as r:
                    assert r.status==206 and r.headers['Content-Range']==f'bytes {a}-{b}/{self.total}'
                    assert r.headers.get('ETag')==self.etag
                    data=r.read(b-a+2)
                    assert len(data)==b-a+1
                    return data
            except Exception:
                if attempt==2:raise
                time.sleep(1)
    def read(self,n):
        while len(self.buffer)<n and self.next_index in self.futures:
            i=self.next_index;self.buffer+=self.futures.pop(i).result();self.next_index+=1;self.schedule(i+4)
        out,self.buffer=self.buffer[:n],self.buffer[n:];self.position+=len(out)
        return out
    def close(self):
        for f in self.futures.values():f.cancel()
        self.pool.shutdown(wait=True,cancel_futures=True)
