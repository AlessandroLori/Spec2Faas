"""Read and attest catalogued SeBS assets and auxiliary files.

The original generator is executed only in the isolated reference worker.
The host reads data from the existing asset archive; it never executes input.py.
"""
from __future__ import annotations

import csv
import os
import tempfile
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

    # External acquisition is supplemental: never rewrite the historical ZIP
    # or pretend that the downloaded graph was part of that archive.
    VIDEO_BENCHMARK = '600.workflows/650.vid'
    EXCAMERA_BENCHMARK = '600.workflows/680.excamera'
    MODEL_NAME = 'frozen_inference_graph.pb'
    MODEL_SHA256 = 'e12cca9868c73f83940adafdcb18cda429ff398454505a721f95277b728c82af'
    MODEL_ARCHIVE_SHA256 = '0f898f96d6c416de192c516fb6fa773ae9f5ee253eb2ab4015445fbd6eb0ab76'
    MODEL_URL = ('https://storage.googleapis.com/download.tensorflow.org/models/object_detection/'
                 'faster_rcnn_resnet50_coco_2018_01_28.tar.gz')
    MODEL_CONFIG = 'faster_rcnn_resnet50_coco_2018_01_28.pbtxt'
    MODEL_CONFIG_SHA256 = '2df77d1c844f1f3e740256d74151c03b9207280ed6fb49fba0e7d76af416c9b2'
    EXTERNAL_CATALOG = 'catalog/external_assets.json'
    WORKFLOW_ASSET_LIMIT = 128 * 1024 * 1024

    @classmethod
    def _contained(cls, root, relative):
        root = Path(root).resolve()
        target = root / cls._path(relative)
        if not target.resolve().is_relative_to(root):
            raise ValueError('Asset path escapes ReDataset')
        return target

    @classmethod
    def _model_entry(cls, size):
        if type(size) is not int or not 0 < size <= cls.WORKFLOW_ASSET_LIMIT:
            raise ValueError('Invalid original graph size')
        sha = cls.MODEL_SHA256
        return {'source_id':'sebs-data-workflows', 'branch':'workflows',
                'benchmark_key':cls.VIDEO_BENCHMARK,
                'source_path':cls.VIDEO_BENCHMARK+'/'+cls.MODEL_NAME,
                'dataset_path':f'assets/by_sha256/{sha[:2]}/{sha}__{cls.MODEL_NAME}',
                'sha256':sha, 'size_bytes':size, 'type':'model_or_model_config',
                'origin_url':cls.MODEL_URL, 'origin_archive_sha256':cls.MODEL_ARCHIVE_SHA256,
                'license_status':'not_individually_verified'}

    @staticmethod
    def _checked_stream(stream, size, sha, *, output=None):
        digest=hashlib.sha256()
        total=0
        while chunk := stream.read(1024*1024):
            total+=len(chunk)
            if total>size:
                raise ValueError('Asset exceeds attested size')
            digest.update(chunk)
            if output is not None:
                output.write(chunk)
        if total!=size or digest.hexdigest()!=sha:
            raise ValueError('Asset SHA-256 or size differs from catalogue')

    @classmethod
    def _external_entries(cls, repository):
        path=cls._contained(repository.root,cls.EXTERNAL_CATALOG)
        if not path.exists():
            return []
        rows=json.loads(path.read_text(encoding='utf-8'))
        if (type(rows) is not list or len(rows)!=1 or type(rows[0]) is not dict
                or rows[0]!=cls._model_entry(rows[0].get('size_bytes'))):
            raise ValueError('Unrecognized external workflow asset catalogue')
        return rows

    @classmethod
    def import_video_model(cls, repository, source_file):
        """One-time import from any path; runtime uses only dataset-relative identity."""
        source=Path(source_file)
        if not source.is_file():
            raise FileNotFoundError(source)
        entry=cls._model_entry(source.stat().st_size)
        existing=cls._external_entries(repository)
        if existing and existing!=[entry]:
            raise ValueError('Conflicting external asset catalogue')
        target=cls._contained(repository.root,entry['dataset_path'])
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            with target.open('rb') as stream:
                cls._checked_stream(stream,entry['size_bytes'],entry['sha256'])
            with source.open('rb') as stream:
                cls._checked_stream(stream,entry['size_bytes'],entry['sha256'])
        else:
            temp=None
            try:
                with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as out, source.open('rb') as stream:
                    temp=Path(out.name)
                    cls._checked_stream(stream,entry['size_bytes'],entry['sha256'],output=out)
                # Atomic, no overwrite even if another import races.
                os.link(temp,target)
                target.chmod(0o644)
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)
        catalog=cls._contained(repository.root,cls.EXTERNAL_CATALOG)
        if not existing:
            temp=None
            try:
                with tempfile.NamedTemporaryFile(dir=catalog.parent,mode='w',encoding='utf-8',delete=False) as out:
                    temp=Path(out.name)
                    json.dump([entry],out,indent=2,sort_keys=True)
                    out.write('\n')
                os.link(temp,catalog)
                catalog.chmod(0o644)
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)
        return entry

    @classmethod
    def workflow_asset(cls, repository, benchmark, name, *, source_id="sebs-data-workflows"):
        """Resolve one reviewed original asset from extracted data or the original ZIP."""
        cls._path(benchmark); cls._path(name)
        path=benchmark+'/'+name
        if source_id=='sebs-data-workflows' and benchmark==cls.VIDEO_BENCHMARK and name==cls.MODEL_NAME:
            rows=cls._external_entries(repository)
            if not rows:
                raise FileNotFoundError('Import the original model into ReDataset first')
            row=rows[0]
            target=cls._contained(repository.root,row['dataset_path'])
            with target.open('rb') as stream:
                cls._checked_stream(stream,row['size_bytes'],row['sha256'])
            # Return a path for the large graph, never base64 or LLM data.
            return row,target
        with cls._contained(repository.root,'catalog/asset_occurrences.csv').open(newline='',encoding='utf-8') as stream:
            rows=[r for r in csv.DictReader(stream) if r['source_id']==source_id
                  and r['benchmark_key']==benchmark and r['source_path']==path]
        if len(rows)!=1:
            raise ValueError('Missing or ambiguous workflow asset: '+path)
        row=rows[0]; size=int(row['size_bytes']); sha=row['sha256']
        if not 0 < size <= cls.WORKFLOW_ASSET_LIMIT or not re.fullmatch('[a-f0-9]{64}',sha):
            raise ValueError('Invalid workflow asset metadata')
        if benchmark==cls.VIDEO_BENCHMARK and name==cls.MODEL_CONFIG and sha!=cls.MODEL_CONFIG_SHA256:
            raise ValueError('Unexpected original Faster R-CNN configuration')
        member=row['asset_zip_member']
        target=cls._contained(repository.root, member)
        if target.is_file():
            with target.open('rb') as stream:
                cls._checked_stream(stream,size,sha)
            return row,target
        archive=cls.archive_path(repository)
        import io
        with zipfile.ZipFile(archive) as z:
            infos=[i for i in z.infolist() if i.filename==member]
            if len(infos)!=1 or infos[0].is_dir() or infos[0].file_size!=size:
                raise ValueError('Invalid or ambiguous workflow ZIP member')
            buffer=io.BytesIO()
            with z.open(infos[0]) as stream:
                cls._checked_stream(stream,size,sha,output=buffer)
        return row,buffer.getvalue()

    @classmethod
    def check_video_assets(cls, repository):
        return [cls.workflow_asset(repository,cls.VIDEO_BENCHMARK,name)[0]
                for name in (cls.MODEL_NAME,cls.MODEL_CONFIG,'video_test.mp4')]

    @classmethod
    def check_excamera_assets(cls, repository):
        return [cls.workflow_asset(repository,cls.EXCAMERA_BENCHMARK,name)[0]
                for name in ('vpxenc','vpxdec','xc-terminate-chunk','xc-dump','xc-enc',
                             'xc-decode-bundle','xc-framesize','xc-merge',
                             *(f'vid/{i:08d}.y4m' for i in range(7)))]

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


def main():
    import argparse
    from app.redataset import ReDatasetRepository
    parser=argparse.ArgumentParser(description='Import and verify original workflow assets')
    parser.add_argument('--dataset-root',type=Path)
    sub=parser.add_subparsers(dest='operation',required=True)
    imp=sub.add_parser('import-video-model')
    imp.add_argument('model',type=Path)
    sub.add_parser('check-video')
    sub.add_parser('check-excamera')
    args=parser.parse_args()
    repo=ReDatasetRepository(args.dataset_root)
    if args.operation=='import-video-model':
        result=ProviderAssetSetup.import_video_model(repo,args.model)
    elif args.operation=='check-video':
        result=ProviderAssetSetup.check_video_assets(repo)
    else:
        result=ProviderAssetSetup.check_excamera_assets(repo)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
