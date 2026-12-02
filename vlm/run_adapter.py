"""Run a trusted local inference adapter once per frozen case; no hosted requests here."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

from vlm.evaluate import load_cases, sha


def run(manifest, output, model, revision, command, timeout):
    _, cases = load_cases(manifest)
    digest = sha(manifest)
    with output.open('x', encoding='utf-8') as stream:
        for ident, (case, image, _) in cases.items():
            if sha(image) != case['sha256']:
                raise ValueError(f'input changed after manifest verification: {ident}')
            # Replace whole arguments only; don't interpolate prompts into shell source.
            substitutions = {'{image}': str(image), '{prompt}': case['prompt'], '{case_id}': ident}
            argv = [substitutions.get(part, part) for part in command]
            row = dict(case_id=ident, model=model, revision=revision, manifest_sha256=digest)
            start = perf_counter()
            try:
                proc = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True,
                                      encoding='utf-8', errors='replace', timeout=timeout, check=False)
                row['raw'] = proc.stdout.strip()
                if proc.returncode:
                    row['error'] = f'exit {proc.returncode}: {proc.stderr[-2000:].strip()}'
            except (subprocess.TimeoutExpired, OSError) as exc:
                row['error'] = type(exc).__name__
            row['latency_ms'] = round((perf_counter() - start) * 1000, 2)
            stream.write(json.dumps(row) + '\n')
            stream.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--model', required=True)
    p.add_argument('--revision', required=True)
    p.add_argument('--timeout', type=float, default=90)
    p.add_argument('--argv-json', required=True, help='JSON argv for a trusted local adapter; include {image} and {prompt} as whole arguments.')
    args = p.parse_args()
    command = json.loads(args.argv_json)
    if (not isinstance(command, list) or not all(isinstance(x, str) and x for x in command)
            or not {'{image}', '{prompt}'}.issubset(command) or args.timeout <= 0):
        p.error('invalid argv or timeout')
    run(args.manifest, args.output, args.model, args.revision, command, args.timeout)


if __name__ == '__main__':
    main()
