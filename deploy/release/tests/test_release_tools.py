"""Exercise release gates without contacting Docker or changing host services."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1]


class ReleaseGates(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'bin').mkdir()
        self.env = dict(os.environ, PATH=str(self.root / 'bin') + ':' + os.environ['PATH'])

    def docker(self, content):
        path = self.root / 'bin/docker'
        path.write_text('#!/bin/sh\n' + content + '\n')
        path.chmod(0o755)

    def run_tool(self, *args, optimized=False):
        env = dict(self.env)
        if optimized:
            env['PYTHONOPTIMIZE'] = '1'
        return subprocess.run(args, env=env, capture_output=True, text=True)

    def test_packaging_rejects_optimization(self):
        result = self.run_tool(sys.executable, str(TOOLS / 'package.py'), optimized=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('without -O', result.stderr)

    def test_runtime_validation_rejects_optimization(self):
        result = self.run_tool(sys.executable, str(TOOLS / 'verify_runtime.py'), optimized=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('without -O', result.stderr)

    def test_packaging_rejects_wrong_validation_marker(self):
        validation = self.root / 'work/validation-amd64'
        validation.mkdir(parents=True)
        (validation / 'PASSED').write_text('VALIDATION_PASSED linux/arm64\n')
        self.docker('echo docker-must-not-run >&2; exit 99')
        result = self.run_tool(sys.executable, str(TOOLS / 'package.py'), '--arch', 'amd64', '--release-root', str(self.root))
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('docker-must-not-run', result.stderr)
        self.assertFalse((self.root / 'pruned-sandbox-20261111-linux-amd64').exists())

    def test_image_verification_checks_content_not_docker_id(self):
        shutil.copy2(TOOLS / 'verify-image.py', self.root / 'bin')
        (self.root / 'images.txt').write_text('test:amd64\n')
        (self.root / 'PLATFORM').write_text('linux/amd64\n')
        expected = dict(Os='linux', Architecture='amd64', Config={'Env': ['MODE=test']}, RootFS={'Layers': ['sha256:a']}, Id='old')
        (self.root / 'image-inspect.json').write_text(json.dumps(expected))
        actual = dict(expected, Id='containerd-id')
        for mismatch in (False, True):
            if mismatch:
                actual['RootFS'] = {'Layers': ['sha256:changed']}
            fixture = self.root / 'actual.json'
            fixture.write_text(json.dumps([actual]))
            self.docker('cat "' + str(fixture) + '"')
            result = self.run_tool(sys.executable, str(self.root / 'bin/verify-image.py'))
            self.assertEqual(result.returncode == 0, not mismatch, result.stderr)

    def test_validation_requires_internal_network(self):
        validation = self.root / 'validation-amd64'
        validation.mkdir()
        (validation / 'PASSED').write_text('stale pass')
        self.docker('echo false')
        result = self.run_tool('bash', str(TOOLS / 'validate-image.sh'), 'amd64', str(self.root))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('network create --internal', result.stderr)
        self.assertFalse((validation / 'PASSED').exists())

    def test_start_rejects_extra_arguments_before_docker(self):
        self.docker('echo docker-must-not-run >&2; exit 99')
        result = self.run_tool('bash', str(TOOLS / 'start.sh'), '--wsl', 'extra')
        self.assertEqual(result.returncode, 2)
        self.assertNotIn('docker-must-not-run', result.stderr)


if __name__ == '__main__':
    unittest.main()
