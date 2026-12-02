"""Run a matched procedural Gemini comparison. Requires owner free-tier confirmation."""
import argparse
from base64 import b64encode
import json
import os
from pathlib import Path
from time import perf_counter

from vlm.evaluate import load_cases, prepare, sha

MODELS = ('gemini-3.8-flash', 'gemini-robotics-er-2-preview')


def validate_procedural(manifest):
    """Cryptographically match the exact generated suite; labels alone aren't sufficient."""
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as sandbox:
        expected = Path(sandbox) / 'reference'
        prepare(expected)
        if sha(expected / 'manifest.json') != sha(manifest):
            raise ValueError('Only the exact repo-generated procedural manifest may be sent by this adapter.')
    return load_cases(manifest)[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--model', required=True, choices=MODELS)
    p.add_argument('--confirmed-free-project', action='store_true')
    args = p.parse_args()
    key = os.getenv('GEMINI_API_KEY')
    if not key or not args.confirmed_free_project:
        p.exit(2, 'BLOCKED: configure GEMINI_API_KEY locally from the confirmed free-tier project (billing disabled). Do not share the key.\n')
    cases = validate_procedural(args.manifest)
    from google import genai
    from google.genai import errors, types

    client = genai.Client(api_key=key, http_options=types.HttpOptions(
        api_version='v1beta', timeout=40000, retry_options=types.HttpRetryOptions(attempts=1)))
    digest = sha(args.manifest)
    with args.output.open('x', encoding='utf-8') as stream:
        blocked = None
        for ident, (case, image, _) in cases.items():
            row = dict(case_id=ident, model=args.model, revision=args.model,
                       manifest_sha256=digest, latency_ms=None)
            if blocked:
                row['error'] = f'not attempted after {blocked}'
            else:
                if sha(image) != case['sha256']:
                    raise ValueError(f'procedural image changed: {ident}')
                start = perf_counter()
                try:
                    response = client.interactions.create(
                        model=args.model, store=False,
                        input=[{'type': 'image', 'data': b64encode(image.read_bytes()).decode('ascii'),
                                'mime_type': 'image/png'}, {'type': 'text', 'text': case['prompt']}])
                    row['raw'] = response.output_text or ''
                    row['provider_model'] = getattr(response, 'model', None)
                except errors.APIError as e:
                    row['error'] = f'HTTP {e.code}'
                    if e.code in {401, 403, 404, 429}:
                        blocked = row['error']
                except Exception as e:
                    row['error'] = type(e).__name__  # Do not leak credentials or request contents.
                    blocked = row['error']
                row['latency_ms'] = round((perf_counter()-start)*1000, 2)
            stream.write(json.dumps(row) + '\n')
            stream.flush()
    client.close()
    return 1 if blocked else 0


if __name__ == '__main__':
    raise SystemExit(main())
