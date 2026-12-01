"""Read and attest catalogued SeBS assets and auxiliary files.

The original generator is executed only in the isolated reference worker.
The host reads data from the existing asset archive; it never executes input.py.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path, PurePosixPath

from app.providers.ProviderRuntimeProfile import ProviderRuntimeProfile
from app.validation.HumanevalCases import UnsupportedTestFormat


class ProviderAssetSetup:
    ARCHIVE = 'ReDataset_assets_v1.zip'
    MAX_FILES = 128
    @staticmethod
    def _path(value: str) -> PurePosixPath:
        if type(value) is not str or '\\' in value or '\x00' in value:
            raise ValueError('Invalid asset path')
        path = PurePosixPath(value)
        if (not path.parts or path.is_absolute() or path.as_posix() != value
                or any(p.startswith('.') for p in path.parts)):
            raise ValueError('Invalid asset path: ' + value)
        return path

    @classmethod
    def archive_path(cls, repository) -> Path:
        return repository.root.parent / cls.ARCHIVE

    def __init__(self, repository, source, *, profile: ProviderRuntimeProfile):
        self.profile = profile
        self.go_auxiliary_files: dict[str, bytes] = {}
        self.auxiliary_provenance: dict[str, str] = {}
        path = self._path(source.candidate.source_path)
        if path.parts[0] != 'benchmarks' or path.parts[-2:] != ('python', 'function.py'):
            raise UnsupportedTestFormat('provider_asset_source_path_not_supported')
        self.benchmark_key = PurePosixPath(*path.parts[1:-2]).as_posix()
        self.data_dir = 'sebs/benchmarks-data/' + self.benchmark_key
        archive = self.archive_path(repository)
        if not archive.is_file():
            raise UnsupportedTestFormat('provider_asset_archive_missing: ' + str(archive))
        self.assets: dict[str, bytes] = {}
        self.manifest: dict[str, str] = {}
        self.files: dict[str, bytes] = {}
        try:
            with (repository.root / 'catalog/asset_occurrences.csv').open(newline='', encoding='utf-8') as stream:
                rows = [r for r in csv.DictReader(stream) if r['source_id'] == 'sebs-data-master'
                        and r['benchmark_key'] == self.benchmark_key]
            if not rows or len(rows) > self.MAX_FILES:
                raise ValueError('Missing or excessive catalogued assets')
            total = 0
            with zipfile.ZipFile(archive) as z:
                for row in rows:
                    relative = self._path(row['source_path']).relative_to(self._path(self.benchmark_key)).as_posix()
                    self._path(relative)
                    size = int(row['size_bytes'])
                    sha = row['sha256']
                    if (relative in self.assets or not re.fullmatch('[a-f0-9]{64}', sha)
                            or not 0 <= size <= self.profile.asset_file_limit):
                        raise ValueError('Invalid asset metadata: ' + relative)
                    total += size
                    if total > self.profile.asset_total_limit:
                        raise ValueError('Asset size limit exceeded')
                    member = self._path(row['asset_zip_member']).as_posix()
                    info = z.getinfo(member)
                    if sum(1 for entry in z.infolist() if entry.filename == member) != 1:
                        raise ValueError('Duplicate ZIP member: ' + member)
                    if info.file_size != size or info.is_dir():
                        raise ValueError('Asset size differs from catalogue: ' + relative)
                    with z.open(info) as f:
                        data = f.read(size + 1)
                    if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
                        raise ValueError('Asset SHA-256 differs from catalogue: ' + relative)
                    self.assets[relative] = data
                    self.manifest[relative] = sha
                    self.files[f'{self.data_dir}/{relative}'] = data
            # The original compression oracle imports sebs.utils.get_project_root.
            # Stage the exact module in a namespace package, without importing
            # the full SeBS deployment framework via sebs/__init__.py.
            utils = (repository.root / 'sources/sebs-master/sebs/utils.py').resolve()
            if not utils.is_relative_to(repository.root):
                raise ValueError('Invalid SeBS utility path')
            self.files['sebs/utils.py'] = utils.read_bytes()
            for spec in self.profile.auxiliary_files:
                name = self._path(spec.target_path).as_posix()
                relative = (repository.root / 'sources' / source.candidate.source_id / path.parent / spec.source_path).resolve()
                source_root = (repository.root / 'sources' / source.candidate.source_id).resolve()
                if not relative.is_relative_to(source_root):
                    raise ValueError('Invalid original auxiliary path')
                relative_name = relative.relative_to(source_root).as_posix()
                with (repository.root / 'catalog/source_files.csv').open(newline='', encoding='utf-8') as stream:
                    records = [r for r in csv.DictReader(stream) if r['source_id'] == source.candidate.source_id
                               and r['source_path'] == relative_name]
                if len(records) != 1:
                    raise ValueError('Original auxiliary catalogue entry missing or ambiguous')
                if spec.repository_auxiliary:
                    labels = [a for a in source.auxiliary_files if a.relative_path == spec.source_path]
                    if len(labels) != 1:
                        raise ValueError('Original auxiliary file missing or ambiguous')
                    content = labels[0].content
                else:
                    content = relative.read_bytes()
                digest = hashlib.sha256(content).hexdigest()
                if (len(content) != int(records[0]['size_bytes']) or len(content) > 2_000_000
                        or digest != records[0]['sha256']):
                    raise ValueError('Original auxiliary file hash or size mismatch')
                self.files['function/' + name] = content
                self.go_auxiliary_files[name] = content
                if spec.provenance_key:
                    self.auxiliary_provenance[spec.provenance_key] = digest
            if not self.profile.required_assets <= self.manifest.keys():
                raise ValueError('Required original assets missing')

        except (OSError, KeyError, ValueError, zipfile.BadZipFile, RuntimeError) as exc:
            raise UnsupportedTestFormat('provider_original_assets_not_ready: ' + str(exc)) from exc

    def provenance(self) -> dict:
        return {'asset_archive': self.ARCHIVE, 'asset_manifest': self.manifest,
                'asset_manifest_sha256': hashlib.sha256(json.dumps(self.manifest, sort_keys=True,
                    separators=(',', ':')).encode()).hexdigest(),
                'asset_count': len(self.assets), 'asset_total_bytes': sum(map(len,self.assets.values())),
                'original_sebs_utils_sha256': hashlib.sha256(self.files['sebs/utils.py']).hexdigest(),
                **self.auxiliary_provenance,
                **({'go_auxiliary_manifest': {name: hashlib.sha256(data).hexdigest()
                                             for name, data in self.go_auxiliary_files.items()}}
                   if any(s.repository_auxiliary for s in self.profile.auxiliary_files) else {})}
