"""Selective, pinned, checksum-verified SmolVLM2 acquisition (no remote code).

Downloaded files stay isolated one per empty source directory. A separate prepared
model directory uses local hard links only after hash verification. Run with Python
3.11 -I from the project root; never execute Python from downloaded directories.
"""
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from huggingface_hub import HfApi

ROOT=Path(__file__).resolve().parent.parent
REPO='HuggingFaceTB/SmolVLM2-500M-Video-Instruct'
REVISION='4cde9d208e19519c36917aa170fffc7e381aa0ad'
BASE=ROOT/'models/pretrained/smolvlm2_500m'
RAW=BASE/'source_files'
PREPARED=BASE/'prepared'
MANIFEST=ROOT/'models/registry/smolvlm2_500m_source.json'
FILES=('added_tokens.json','chat_template.json','config.json','generation_config.json',
       'merges.txt','model.safetensors','preprocessor_config.json','processor_config.json',
       'special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.json')
ALLOWED={'huggingface.co','cdn-lfs.huggingface.co','cdn-lfs-us-1.hf.co','cdn-lfs-eu-1.hf.co'}
MAX_PLAN_BYTES=2_200_000_000

def allowed(url):
    parsed=urlparse(url)
    host=parsed.hostname or ''
    return parsed.scheme=='https' and (host in ALLOWED or host.endswith('.xethub.hf.co') or host.endswith('.hf.co'))

def checksum(path, algorithm='sha256'):
    digest=hashlib.new(algorithm)
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()

def git_blob_sha1(path):
    size=path.stat().st_size
    h=hashlib.sha1(f'blob {size}\0'.encode())
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def safe_stream(filename, expected_size, destination):
    url=f'https://huggingface.co/{REPO}/resolve/{REVISION}/{filename}'
    part=destination.with_suffix(destination.suffix+'.part')
    for attempt in range(1,4):
        already=part.stat().st_size if part.exists() else 0
        if already>expected_size:
            raise ValueError('Existing partial exceeds frozen publisher size')
        headers={'User-Agent':'MyOwnCal research dataset audit/0.1'}
        if already:
            headers['Range']=f'bytes={already}-'
        try:
            for hop in range(6):
                if not allowed(url):
                    raise ValueError('Untrusted model-download redirect host')
                response=requests.get(url,headers=headers,timeout=(15,60),stream=True,allow_redirects=False)
                if response.status_code in (301,302,303,307,308):
                    target=urljoin(url,response.headers['Location'])
                    response.close()
                    url=target
                    continue
                break
            else:
                raise ValueError('Too many model-download redirects')
            if already:
                if response.status_code!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {already}-'):
                    response.close()
                    raise ValueError('Server did not confirm exact resumable byte range; keep partial')
            elif response.status_code!=200:
                response.raise_for_status()
            total=already
            with part.open('ab' if already else 'xb') as output:
                for chunk in response.iter_content(chunk_size=1024*1024):
                    if not chunk:
                        continue
                    total+=len(chunk)
                    if total>expected_size:
                        raise ValueError('Received more data than publisher size')
                    output.write(chunk)
                    if total//(100*1024*1024) != (total-len(chunk))//(100*1024*1024):
                        print('PROGRESS',filename,total,'/',expected_size,flush=True)
            response.close()
            if total!=expected_size:
                raise IOError(f'Incomplete transfer {total}/{expected_size}')
            os.replace(part,destination)
            return
        except (requests.RequestException,IOError) as exc:
            print('NETWORK_RETRY',filename,attempt,str(exc)[:170],flush=True)
            if attempt==3:
                raise
            time.sleep(attempt)

def main():
    info=HfApi().model_info(REPO,revision=REVISION,files_metadata=True)
    if info.sha!=REVISION or info.gated or info.card_data.license!='apache-2.0':
        raise ValueError('Pinned model revision/license/access changed')
    siblings={entry.rfilename:entry for entry in info.siblings}
    if any(name not in siblings for name in FILES):
        raise ValueError('Missing required model file in pinned official revision')
    total=sum(siblings[name].size or 0 for name in FILES)
    free=__import__('shutil').disk_usage(ROOT).free
    print('PLAN',REPO,REVISION,'files',len(FILES),'bytes',total,'free_bytes',free,flush=True)
    if total>MAX_PLAN_BYTES or free<total*3:
        raise ValueError('Checkpoint size exceeds plan or there is insufficient free disk')
    records=[]
    for name in FILES:
        item=siblings[name]
        if not item.size or not re.fullmatch(r'[A-Za-z0-9_.-]+',name):
            raise ValueError('Unexpected model filename/size')
        folder=RAW/hashlib.sha256(name.encode()).hexdigest()[:20]
        path=folder/name
        if not path.exists():
            folder.mkdir(parents=True,exist_ok=True)
            if any(p for p in folder.iterdir() if p!=path.with_suffix(path.suffix+'.part')):
                raise ValueError('Nonempty isolated source directory has unexpected files')
            safe_stream(name,item.size,path)
        if path.stat().st_size!=item.size:
            raise ValueError('Stored model file has unexpected size: '+name)
        publisher=item.lfs.get('sha256') if item.lfs else item.blob_id
        method='sha256' if item.lfs else 'git-blob-sha1'
        actual=checksum(path) if item.lfs else git_blob_sha1(path)
        if not publisher or publisher!=actual:
            raise ValueError(f'Publisher checksum mismatch for {name}; do not load this file')
        records.append({'name':name,'bytes':item.size,'publisher_hash':publisher,'hash_method':method,
                        'local_sha256':checksum(path),'source_url':f'https://huggingface.co/{REPO}/blob/{REVISION}/{name}'})
        print('VERIFIED',name,item.size,method,publisher,flush=True)
    PREPARED.mkdir(parents=True,exist_ok=True)
    for record in records:
        source=RAW/hashlib.sha256(record['name'].encode()).hexdigest()[:20]/record['name']
        destination=PREPARED/record['name']
        if destination.exists():
            if checksum(destination)!=record['local_sha256']:
                raise ValueError('Prepared model file differs; inspect, never overwrite')
        else:
            os.link(source,destination)
    manifest={'schema_version':1,'model_id':REPO,'revision':REVISION,'license':'Apache-2.0 (per official model card)',
              'prepared_directory':str(PREPARED),'total_bytes':total,'files':records,
              'created_utc':datetime.now(timezone.utc).isoformat(),
              'status':'downloaded_verified_not_evaluated','trust_remote_code':False}
    if MANIFEST.exists():
        old=json.loads(MANIFEST.read_text(encoding='utf-8'))
        if old.get('revision')!=REVISION or old.get('files')!=records:
            raise ValueError('Existing model manifest differs; inspect before overwrite')
    MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print('READY',PREPARED,'bytes',total)

if __name__=='__main__':
    main()
