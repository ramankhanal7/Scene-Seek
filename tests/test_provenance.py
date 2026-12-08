"""Checkpoints match the experiment definitions and the provenance manifest.
Skipped on a fresh clone, where checkpoints/v2 does not exist."""
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'scripts'))
CKPTS = sorted((ROOT/'checkpoints/v2').glob('*.pt'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipUnless(CKPTS, 'no v2 checkpoints in this checkout')
class Provenance(unittest.TestCase):
    def test_stored_config_matches_experiments(self):
        import torch
        from train_v2 import EXPERIMENTS
        for ck in CKPTS:
            st = torch.load(ck, map_location='cpu', weights_only=True)
            self.assertEqual(ck.name, f"{st['experiment']}_s{st['seed']}.pt")
            self.assertEqual(st['config'], EXPERIMENTS[st['experiment']], ck.name)

    @unittest.skipUnless((ROOT/'checkpoints/v2/MANIFEST.json').exists(), 'run scripts/provenance_v2.py')
    def test_manifest_hashes_match_files(self):
        manifest = json.loads((ROOT/'checkpoints/v2/MANIFEST.json').read_text())
        listed = {Path(c['file']).name: c for c in manifest['checkpoints']}
        self.assertEqual(set(listed), {c.name for c in CKPTS})
        for ck in CKPTS:
            self.assertEqual(listed[ck.name]['sha256'], sha(ck), ck.name)
            self.assertTrue(listed[ck.name]['config_matches_EXPERIMENTS'])


class DemoAssets(unittest.TestCase):
    def test_shipped_demo_model_matches_its_checkpoint(self):
        spec_path = ROOT/'assets/demo_v2/demo_model.json'
        if not spec_path.exists():
            self.skipTest('no shipped demo model')
        spec = json.loads(spec_path.read_text())
        self.assertEqual(sha(ROOT/spec['final']['checkpoint']), spec['final']['sha256'])


if __name__ == '__main__':
    unittest.main()
