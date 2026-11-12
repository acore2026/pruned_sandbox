"""Read-only verification inside an offline image, with optional real GPU inference."""
import argparse,hashlib,importlib.metadata,json,os,platform,subprocess,sys
from pathlib import Path

# Assertions are part of the release acceptance gate, never optional.
if not __debug__:
 raise SystemExit('Release verification requires Python without -O / PYTHONOPTIMIZE')
sys.path.insert(0,'/app')
p=argparse.ArgumentParser();p.add_argument('--arch',required=True);p.add_argument('--gpu',action='store_true');a=p.parse_args()
assert platform.machine() in {'amd64':('x86_64',),'arm64':('aarch64',)}[a.arch]
meta=Path('/usr/local/share/pruned-sandbox-release')
for path,expected in json.loads((meta/'files.json').read_text()).items():
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for data in iter(lambda:f.read(8*1024*1024),b''):h.update(data)
 assert h.hexdigest()==expected,path
print('SOURCE_AND_MODEL_HASHES_OK',flush=True)
subprocess.run(['/opt/venv/bin/python','-m','pip','check'],check=True)
import av,ctranslate2,cv2,numpy as np,torch,torchvision
from transformers import AutoConfig,AutoTokenizer
assert torch.equal(torch.ones(2,2)@torch.ones(2,2),torch.full((2,2),2.0))
assert torchvision.ops.nms(torch.tensor([[0.,0.,2.,2.],[0.,0.,2.,2.]]),torch.tensor([.9,.8]),.5).tolist()==[0]
assert cv2.cvtColor(np.zeros((2,2,3),np.uint8),cv2.COLOR_BGR2GRAY).shape==(2,2)
for codec in ('libx264','libvpx'):av.CodecContext.create(codec,'w')
qwen='/models/intent/Qwen2.5-0.5B-Instruct'
AutoConfig.from_pretrained(qwen,local_files_only=True)
tokenizer=AutoTokenizer.from_pretrained(qwen,local_files_only=True)
assert tokenizer.encode('warning')
assert ctranslate2.contains_model('/models/asr/whisper-large-v3')
try: types=ctranslate2.get_supported_compute_types('cuda');print('CT2_CUDA_TYPES',sorted(types),flush=True)
except RuntimeError as exc:
 if a.gpu or 'driver' not in str(exc).lower():raise
 print('CT2_CUDA_BACKEND_PRESENT_NO_GPU',str(exc),flush=True)
from ultralytics import YOLO
model=YOLO('/models/yolo/sword.pt')
assert 'sword' in model.names.values(),model.names
from services.intent.classifier import RuleIntentClassifier
assert RuleIntentClassifier().classify('Warning.').argument=='warn'
print('OFFLINE_MODEL_AND_LIBRARY_SMOKE_OK',flush=True)
if a.gpu:
 assert torch.cuda.is_available()
 print('GPU',torch.cuda.get_device_name(),flush=True)
 result=model.predict(np.zeros((480,640,3),np.uint8),device=0,verbose=False)
 assert len(result)==1
 print('YOLO_GPU_INFERENCE_OK',flush=True)
 from transformers import AutoModelForCausalLM
 q=AutoModelForCausalLM.from_pretrained(qwen,local_files_only=True,dtype=torch.float16).to('cuda')
 ids=tokenizer('Hello',return_tensors='pt').to('cuda')
 with torch.inference_mode():out=q.generate(**ids,max_new_tokens=2,do_sample=False)
 assert out.shape[1]>ids['input_ids'].shape[1]
 del q;torch.cuda.empty_cache()
 print('QWEN_GPU_INFERENCE_OK',flush=True)
 from faster_whisper import WhisperModel
 asr=WhisperModel('/models/asr/whisper-large-v3',device='cuda',compute_type='float16',local_files_only=True)
 segments,info=asr.transcribe(np.zeros(16000,dtype=np.float32),language='en',beam_size=1,vad_filter=False)
 list(segments)
 print('WHISPER_GPU_INFERENCE_OK',flush=True)
print(json.dumps({n:importlib.metadata.version(n) for n in ('torch','torchvision','ctranslate2','faster-whisper','transformers','ultralytics','aiortc','av')},sort_keys=True))
print('RUNTIME_VALIDATION_PASSED',flush=True)
