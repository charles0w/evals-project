"""python -I dl.py <dataset> <out dir> [prefix ...] : download the files of a public dataset whose path starts with a prefix."""
import json,sys,os,urllib.request,urllib.parse,concurrent.futures as cf,time
ds,out,pre=sys.argv[1],sys.argv[2],tuple(sys.argv[3:])
files=[];url=f"https://huggingface.co/api/datasets/{ds}/tree/main?recursive=1&limit=1000"
while url:
    r=urllib.request.urlopen(url,timeout=40); files+=json.load(r)
    l=r.headers.get('Link') or ''; url=l.split('<')[1].split('>')[0] if 'rel="next"' in l else None
files=[f for f in files if f['type']=='file' and (not pre or f['path'].startswith(pre)) and '..' not in f['path']]
def get(f):
    p=os.path.join(out,f['path'])
    if os.path.exists(p) and os.path.getsize(p)==f['size']: return 0
    os.makedirs(os.path.dirname(p),exist_ok=True)
    for i in range(4):
        try:
            with urllib.request.urlopen(f"https://huggingface.co/datasets/{ds}/resolve/main/{urllib.parse.quote(f['path'])}",timeout=60) as r, open(p+'.part','wb') as o:
                while b:=r.read(1<<20): o.write(b)
            os.replace(p+'.part',p); return f['size']
        except Exception as e: err=e; time.sleep(3*(i+1))
    print('FAILED',f['path'],err); return 0
with cf.ThreadPoolExecutor(8) as ex: n=sum(ex.map(get,files))
print(ds,'files',len(files),'new MB',round(n/1e6))
