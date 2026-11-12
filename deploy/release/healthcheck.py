"""Probe container-internal endpoints; never sends requests to core or robot."""
import json,time,urllib.request
urls=['http://127.0.0.1:9004/health','http://127.0.0.1:9005/health','http://127.0.0.1:8011/health','http://127.0.0.1:28501/healthz','http://127.0.0.1:28502/healthz']
last={};deadline=time.monotonic()+120
while time.monotonic()<deadline:
 good=True
 for url in urls:
  try:
   with urllib.request.urlopen(url,timeout=3) as r:
    assert r.status==200
    last[url]=json.load(r)
  except Exception as exc:last[url]=str(exc);good=False
 if good:
  print(json.dumps(last,ensure_ascii=False,indent=2));print('ALL_FIVE_HEALTH_ENDPOINTS_OK');break
 time.sleep(2)
else:raise SystemExit(json.dumps(last,ensure_ascii=False))
req=urllib.request.Request('http://127.0.0.1:8011/api/v1/intent',data=json.dumps({'text':'Warning.'}).encode(),headers={'Content-Type':'application/json'})
with urllib.request.urlopen(req,timeout=10) as r:
 result=json.load(r)
 assert result['argument']=='warn',result
 print('WARNING_INTENT_OK',json.dumps(result))
