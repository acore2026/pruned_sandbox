#!/usr/bin/env python3
"""Export one tested platform, matching Free6GC 0.4.4 offline package conventions."""
import argparse,datetime,hashlib,io,json,os,re,shutil,subprocess,tarfile
from pathlib import Path

# Assertions are part of the release acceptance gate, never optional.
if not __debug__:
 raise SystemExit('Release verification requires Python without -O / PYTHONOPTIMIZE')
p=argparse.ArgumentParser();p.add_argument('--arch',choices=['amd64','arm64'],required=True);p.add_argument('--release-root',type=Path,required=True);a=p.parse_args()
root=a.release_root.resolve();work=root/'work';tool=Path(__file__).resolve().parent
version='20261111';image=f'pruned-sandbox:{version}-{a.arch}';name=f'pruned-sandbox-{version}-linux-{a.arch}'
validation=work/f'validation-{a.arch}'
assert (validation/'PASSED').read_text().strip()==f'VALIDATION_PASSED linux/{a.arch}'
meta=json.loads(subprocess.check_output(['docker','image','inspect','--platform',f'linux/{a.arch}',image]))[0]
assert meta['Architecture']==a.arch and meta['Os']=='linux'
tested=json.loads((validation/'image-inspect.json').read_text())[0]
assert all(tested[k]==meta[k] for k in ('Config','RootFS','Architecture','Os')),'Image changed after validation'
out=root/name;out.mkdir(exist_ok=False)
(out/'images').mkdir();(out/'bin').mkdir();(out/'sources').mkdir();(out/'validation').mkdir()
for n in ('README.md','compose.yml','compose.wsl.yml','sandbox.env.example'):shutil.copy2(tool/n,out/n)
for n in ('load.sh','start.sh','verify-image.py'):shutil.copy2(tool/n,out/'bin'/n)
shutil.copytree(tool,out/'sources/release-tools',ignore=shutil.ignore_patterns('__pycache__'))
shutil.copytree(validation,out/'validation',dirs_exist_ok=True)
shutil.copytree(root/'reference',out/'reference')
(out/'PLATFORM').write_text(f'linux/{a.arch}\n');(out/'VERSION').write_text(version+'\n');(out/'images.txt').write_text(image+'\n');(out/'IMAGE-ID').write_text(meta['Id']+'\n')
(out/'image-inspect.json').write_text(json.dumps(meta,indent=2)+'\n')
# Save exact app source snapshot without models, caches or production configuration.
ctx=work/'context'
with tarfile.open(out/'sources/pruned_sandbox.tar.gz','w:gz') as t:
 for item in sorted(ctx.iterdir()):
  if item.name in ('models','release-meta'):continue
  t.add(item,arcname=item.name,filter=lambda i: None if '__pycache__' in Path(i.name).parts else i)
base_tag='pruned-sandbox:20261105-web-preview' if a.arch=='amd64' else 'pruned_sandbox:54e0301-arm64-models'
base=json.loads(subprocess.check_output(['docker','image','inspect',base_tag]))[0]
checks=json.loads((ctx/'release-meta/files.json').read_text());source=json.loads((ctx/'release-meta/source.json').read_text())
manifest={'format':'pruned-sandbox-offline/v1','version':version,'platform':f'linux/{a.arch}','source':source,'image':image,'image_id':meta['Id'],'base_image':base_tag,'base_image_id':base['Id'],'built_on':'local host /home/huawei','bundled_file_sha256':checks,'reference':'Huawei Cloud free6gc 0.4.4 package.sh; platform-specific docker save and checksums','hardware_target':'GB10 sm_120 CUDA 13' if a.arch=='arm64' else 'x86_64 NVIDIA GPU CUDA 13','created_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
(out/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
testlog=(validation/'tests.log').read_text();counts=re.findall(r'(\d+) passed',testlog)
assert counts and not re.search(r'\d+ failed|\d+ error',testlog),testlog[-1000:]
results={'platform':f'linux/{a.arch}','unit_tests':int(counts[-1]),'runtime_hashes_and_imports':'passed','offline_health_endpoints':5,'warning_intent':'passed','gpu_inference':'Whisper, Qwen, YOLO passed on RTX 5090' if a.arch=='amd64' else 'not performed; QEMU validation only','full_core_robot_glasses_e2e':'not performed','services_on_host':'not modified'}
(out/'validation/results.json').write_text(json.dumps(results,indent=2)+'\n')
# Explicit platform prevents a Docker archive silently containing the other architecture.
archive=out/'images/images.tar.gz'
with archive.open('wb') as f:
 save=subprocess.Popen(['docker','save','--platform',f'linux/{a.arch}',image],stdout=subprocess.PIPE)
 compress=subprocess.Popen(['pigz','-1','-p','4'],stdin=save.stdout,stdout=f);save.stdout.close()
 assert compress.wait()==0 and save.wait()==0
documents={}
with tarfile.open(archive,mode='r|gz') as t:
 for entry in t:
  if entry.isfile() and entry.size<1024*1024:
   try:documents[entry.name]=json.load(t.extractfile(entry))
   except (ValueError,UnicodeDecodeError):pass
 listing=documents['manifest.json'];assert len(listing)==1
 cfg=documents[listing[0]['Config']]
 assert cfg['architecture']==a.arch and cfg['os']=='linux'
 assert listing[0]['RepoTags']==[image]
 print('EXPORTED_IMAGE_PLATFORM_VERIFIED',a.arch,flush=True)
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for d in iter(lambda:f.read(8*1024*1024),b''):h.update(d)
 return h.hexdigest()
files=sorted(x for x in out.rglob('*') if x.is_file())
(out/'SHA256SUMS').write_text(''.join(sha(x)+'  '+str(x.relative_to(out))+'\n' for x in files))
# The image payload is already gzip compressed; retain an ordinary .tar.gz package.
final=root/(name+'.tar.gz')
with final.open('wb') as f:
 compressor=subprocess.Popen(['pigz','-1','-p','4'],stdin=subprocess.PIPE,stdout=f)
 with tarfile.open(fileobj=compressor.stdin,mode='w|') as t:t.add(out,arcname=name)
 compressor.stdin.close()
 assert compressor.wait()==0
(root/(final.name+'.sha256')).write_text(sha(final)+'  '+final.name+'\n')
print('PACKAGE_COMPLETE',final,final.stat().st_size,flush=True)
