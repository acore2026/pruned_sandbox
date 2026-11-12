#!/usr/bin/env python3
"""Verify runtime content across Docker classic/containerd image ID formats."""
import json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
image=(root/'images.txt').read_text().strip()
platform=(root/'PLATFORM').read_text().strip()
actual=json.loads(subprocess.check_output(['docker','image','inspect','--platform',platform,image]))[0]
expected=json.loads((root/'image-inspect.json').read_text())
for key in ('Os','Architecture','Config','RootFS'):
    if actual[key]!=expected[key]:raise SystemExit('Image content mismatch: '+key)
print('IMAGE_RUNTIME_CONTENT_VERIFIED',platform,image)
