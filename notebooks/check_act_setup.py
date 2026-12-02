"""Execute the notebook's Python cells locally; no Jupyter or ML dependencies."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shlex
import sys
from tempfile import TemporaryDirectory
import unittest


NOTEBOOK = Path(__file__).with_name('colab_act_setup.ipynb')


class ActSetupCheck(unittest.TestCase):
    def setUp(self):
        self.cells = json.loads(NOTEBOOK.read_text(encoding='utf-8'))['cells']
        self.code = [cell for cell in self.cells if cell['cell_type'] == 'code']
        self.assertTrue(self.code)
        self.assertTrue(all(c['execution_count'] is None and c['outputs'] == [] for c in self.code))

    def execute(self, **settings):
        namespace = {'__name__': '__main__'}
        stdout = StringIO()
        with redirect_stdout(stdout):
            for cell in self.code:
                exec(compile(''.join(cell['source']), f'{NOTEBOOK.name}:{cell["id"]}', 'exec'), namespace)
                if cell['id'] == 'settings':
                    namespace.update(settings)
        return namespace, stdout.getvalue()

    def test_default_run_is_inert(self):
        ns, text = self.execute()
        self.assertEqual(ns['install_command'], [sys.executable, '-m', 'pip', 'install', 'lerobot==0.4.4'])
        self.assertIsNone(ns['train_command'])
        self.assertIn('No training command generated', text)

    def test_local_metadata_preview(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / 'train export'
            output = Path(temp) / 'new run'
            (root / 'meta').mkdir(parents=True)
            (root / 'meta' / 'info.json').write_text(json.dumps({
                'codebase_version': 'v3.0',
                'features': {
                    'observation.images.d455': {'dtype': 'video', 'shape': [480, 640, 3]},
                    'observation.state': {'dtype': 'float32', 'shape': [14]},
                    'action': {'dtype': 'float32', 'shape': [8]},
                },
            }), encoding='utf-8')
            ns, text = self.execute(DATASET_ROOT=root, OUTPUT_DIR=output)
            command = ns['train_command']
            self.assertEqual(command[:3], [sys.executable, '-m', 'lerobot.scripts.lerobot_train'])
            for flag in (
                f'--dataset.root={root}', f'--output_dir={output}', '--dataset.video_backend=pyav',
                '--dataset.use_imagenet_stats=false', '--policy.type=act', '--policy.device=cpu',
                '--policy.push_to_hub=false', '--wandb.enable=false',
                '--policy.pretrained_backbone_weights=null', '--steps=10', '--save_freq=10',
            ):
                self.assertIn(flag, command)
            self.assertEqual(shlex.split(text.splitlines()[-1].split(': ', 1)[1]), command)
            self.assertEqual(ns['train_env']['HF_HUB_OFFLINE'], '1')
            self.assertEqual(ns['train_env']['WANDB_MODE'], 'disabled')
            self.assertFalse(output.exists())
            with self.assertRaisesRegex(ValueError, 'outside the dataset'):
                self.execute(DATASET_ROOT=root, OUTPUT_DIR=root / 'run')
            with self.assertRaisesRegex(ValueError, 'Expected only observation.images'):
                self.execute(DATASET_ROOT=root, OUTPUT_DIR=output, CAMERA_KEY='observation.images.other')

    def test_missing_export_fails_closed(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / 'missing'
            with self.assertRaisesRegex(ValueError, 'Local meta/info.json not found'):
                self.execute(DATASET_ROOT=root, OUTPUT_DIR=Path(temp) / 'new')


def reject_external_execution(event, args):
    # Regression tripwire for ordinary Python socket and process APIs, not a sandbox.
    if event.startswith('socket.') or event in {
        'subprocess.Popen', 'os.system', 'os.exec', 'os.posix_spawn', 'os.fork', 'os.forkpty',
    }:
        raise AssertionError(f'Structural check attempted {event}')


if __name__ == '__main__':
    sys.addaudithook(reject_external_execution)
    unittest.main(verbosity=2)
