"""Fail if Cargo resolves archive code instead of the local rejection API."""
import json
from pathlib import Path
import subprocess


def main():
    root = Path(__file__).resolve().parent
    graph = json.loads(subprocess.check_output(
        ['cargo', 'metadata', '--locked', '--format-version', '1'], cwd=root, text=True))
    packages = graph['packages']
    archive = [package for package in packages if package['name'] == 'zip']
    assert len(archive) == 1, 'Expected exactly one local archive-rejecting API'
    package = archive[0]
    assert package['source'] is None, 'Registry/git ZIP implementations are forbidden'
    assert Path(package['manifest_path']).resolve() == root / 'zip-disabled' / 'Cargo.toml'
    assert not package['dependencies'], 'The archive-rejecting API must have no dependencies'
    forbidden = {'zstd', 'zstd-safe', 'zstd-sys', 'bzip2', 'bzip2-sys', 'flate2', 'aes'}
    assert not forbidden.intersection(p['name'] for p in packages), 'Archive dependencies returned'
    sys_node = next(node for node in graph['resolve']['nodes']
                    if any(p['id'] == node['id'] and p['name'] == 'torch-sys' for p in packages))
    assert 'download-libtorch' not in sys_node['features'], 'Provide libtorch outside Cargo'
    print('Resolved graph: local archive-rejecting API, no archive/compression dependencies')


if __name__ == '__main__':
    main()
