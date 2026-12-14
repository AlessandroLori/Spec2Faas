"""Shared native dependency image preparation for FFmpeg and LibTorch.

TorchScript exposes a generic CPU tensor forward operation. The generated Go
handler remains responsible for model selection, storage, preprocessing and
postprocessing. No Python interpreter is present in the Go runtime image.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import tempfile
from pathlib import Path
from app.providers.ProviderRuntimeProfile import TORCH_URL, THREAD_ENV, TORCHSCRIPT, FFMPEG


class ProviderNativeRuntime:
    IMAGE = 'spec2faas-sebs-ffmpeg:alpine322-7.0.2-v1'
    WHEEL_SHA256 = 'c7e46fcec401dd990405049d2e2f475e2b397779df2519b544b8aab515195282'
    BINARY_SHA256 = 'e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99'
    VALIDATOR_REQUIREMENT = 'imageio-ffmpeg==0.6.0'

    TORCH_VERSION = '2.0.0'
    TORCH_URL = TORCH_URL
    VISION_URL = 'https://download.pytorch.org/whl/cpu/torchvision-0.15.1%2Bcpu-cp311-cp311-linux_x86_64.whl'
    PYTHON_BASE = 'python:3.11-slim-bookworm'
    RUNTIME_BASE = 'debian:bookworm-slim'
    THREAD_ENV = THREAD_ENV
    PROFILE = {'memory_mib': TORCHSCRIPT.memory_mib, 'tmpfs_mib': TORCHSCRIPT.tmpfs_mib,
               'execution_timeout_seconds': TORCHSCRIPT.go_timeout_seconds, 'pids_limit': TORCHSCRIPT.pids_limit}

    def __init__(self, *, docker: str, profile: str = 'torchscript-cpu'):
        if profile not in ('torchscript-cpu', 'ffmpeg'):
            raise ValueError('Unsupported native dependency profile')
        self.docker = docker
        self.profile = profile
        self.image_id = None
        self.image_tag = None
        self.library_sha256 = None
        self.binary_sha256 = None
        if profile == "ffmpeg":
            return
        self.source = Path(__file__).with_name('native') / 'TorchScriptRunner.cpp'
        self.source_sha256 = hashlib.sha256(self.source.read_bytes()).hexdigest()

    def reference_dockerfile(self):
        if self.profile == "ffmpeg":
            return self._ffmpeg_reference_dockerfile()
        cls = type(self)
        return (f'FROM {cls.PYTHON_BASE}\n'
                'RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 libgomp1 && rm -rf /var/lib/apt/lists/*\n'
                'RUN python -m pip install --no-cache-dir numpy==1.24.0 pillow==10.3.0 '
                f'"{cls.TORCH_URL}" "{cls.VISION_URL}"\n'
                'RUN python -c "import torch, torchvision, numpy, PIL; '
                "assert torch.__version__ == '2.0.0+cpu'; "
                "assert torchvision.__version__ == '0.15.1+cpu'; "
                "assert numpy.__version__ == '1.24.0'; assert PIL.__version__ == '10.3.0'; "
                'assert not torch.cuda.is_available()"\n')

    def _run(self, args, *, timeout=60, **kwargs):
        try:
            result = subprocess.run([self.docker, *args], capture_output=True, text=True,
                                    timeout=timeout, check=False, **kwargs)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Native dependency preparation not executable: {exc}") from exc
        if result.returncode:
            if self.profile == 'ffmpeg':
                raise RuntimeError('FFmpeg environment preparation failed: ' + (result.stderr or result.stdout)[-4000:])
            raise RuntimeError('Native dependency preparation failed: ' + (result.stderr or result.stdout)[-5000:])
        return result.stdout.strip()

    @staticmethod
    def _digest(line):
        value = line.split()[0]
        if not re.fullmatch('[a-f0-9]{64}', value):
            raise RuntimeError('Invalid native dependency digest')
        return value

    def _inspect(self, image):
        return self._run(['image', 'inspect', '--format', '{{.Id}}', image])

    def _sandbox(self, image, *program):
        return self._run(['run', '--rm', '--pull=never', '--network=none', '--read-only',
                          '--cap-drop=ALL', '--security-opt=no-new-privileges', '--user=65534:65534',
                          '--cpus=1', '--memory=2g', '--pids-limit=256',
                          *['--env='+env for env in self.THREAD_ENV], image, *program])

    def ensure_image(self, *, reference_tag=None, reference_id=None):
        if self.profile == 'ffmpeg':
            return self._ensure_ffmpeg_image()
        return self._ensure_torch_image(reference_tag=reference_tag, reference_id=reference_id)

    def before_reference(self):
        if self.profile == 'ffmpeg':
            self.ensure_image()

    def after_reference(self, *, reference_tag, reference_id):
        if self.profile == 'ffmpeg':
            self.attest_reference(reference_id)
        else:
            self.ensure_image(reference_tag=reference_tag, reference_id=reference_id)

    def _ensure_torch_image(self, *, reference_tag, reference_id):
        if self.image_id is not None:
            return self.image_id
        if not re.fullmatch(r'sha256:[a-f0-9]{64}', reference_id) or self._inspect(reference_tag) != reference_id:
            raise RuntimeError('Reference image identity changed before native build')
        # Fingerprint includes native code and the actual local reference image.
        fingerprint = hashlib.sha256((reference_id + self.source_sha256).encode()).hexdigest()[:16]
        tag = 'spec2faas-native-torchscript:cpu200-v1-' + fingerprint
        inspected = subprocess.run([self.docker, 'image', 'inspect', '--format', '{{.Id}}', tag],
                                   capture_output=True, text=True, timeout=20, check=False)
        if inspected.returncode:
            with tempfile.TemporaryDirectory(prefix='spec2faas_native_') as folder:
                root = Path(folder)
                (root / 'runner.cpp').write_bytes(self.source.read_bytes())
                # Build against the SAME LibTorch shipped by the Python CPU wheel.
                # Only necessary C++ libraries and the generic executable enter runtime.
                dockerfile = (f'FROM {reference_tag} AS build\n'
                    'RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*\n'
                    'COPY runner.cpp /tmp/runner.cpp\n'
                    'RUN set -eu; T=$(python -c "import torch, pathlib; print(pathlib.Path(torch.__file__).parent)"); '
                    'ABI=$(python -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"); '
                    'mkdir -p /native/lib; '
                    'g++ -std=c++17 -O1 -g0 -D_GLIBCXX_USE_CXX11_ABI=$ABI '
                    '-I"$T/include" -I"$T/include/torch/csrc/api/include" /tmp/runner.cpp '
                    '-L"$T/lib" -Wl,-rpath,/opt/spec2faas-native/lib -ltorch -ltorch_cpu -lc10 '
                    '-o /native/torchscript-runner; '
                    'cp -L "$T/lib/libtorch.so" "$T/lib/libtorch_cpu.so" "$T/lib/libc10.so" "$T/lib/"libgomp* /native/lib/\n'
                    f'FROM {self.RUNTIME_BASE}\n'
                    'RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*\n'
                    'COPY --from=build /native/lib/ /opt/spec2faas-native/lib/\n'
                    'COPY --from=build /native/torchscript-runner /usr/local/bin/torchscript-runner\n'
                    'ENV LD_LIBRARY_PATH=/opt/spec2faas-native/lib\n'
                    'RUN ldd /usr/local/bin/torchscript-runner && /usr/local/bin/torchscript-runner --version\n')
                (root / 'Dockerfile').write_text(dockerfile)
                self._run(['build', '--pull=false', '--tag', tag, str(root)], timeout=1200)
        if self._inspect(reference_tag) != reference_id:
            raise RuntimeError('Reference image identity changed during native build')
        image_id = self._inspect(tag)
        ref = self._sandbox(reference_id, 'sh', '-ec',
            'T=$(python -c "import torch, torchvision, numpy, PIL, pathlib; '
            "assert torch.__version__ == '2.0.0+cpu'; assert torchvision.__version__ == '0.15.1+cpu'; "
            "assert numpy.__version__ == '1.24.0'; assert PIL.__version__ == '10.3.0'; "
            'print(pathlib.Path(torch.__file__).parent)"); '
            'sha256sum "$T/lib/libtorch_cpu.so" "$T/lib/libtorch.so" "$T/lib/libc10.so"')
        native = self._sandbox(image_id, 'sh', '-ec',
            'torchscript-runner --version; sha256sum /opt/spec2faas-native/lib/libtorch_cpu.so '
            '/opt/spec2faas-native/lib/libtorch.so /opt/spec2faas-native/lib/libc10.so /usr/local/bin/torchscript-runner')
        lines = native.splitlines()
        if len(lines) != 5 or lines[0] != 'torchscript-runner-v1 ' + self.TORCH_VERSION:
            raise RuntimeError('Unexpected TorchScript runtime version')
        digests = [self._digest(line) for line in lines[1:4]]
        if digests != [self._digest(line) for line in ref.splitlines()]:
            raise RuntimeError('Python and Go LibTorch libraries differ')
        self.library_sha256 = dict(zip(('libtorch_cpu.so','libtorch.so','libc10.so'),digests))
        self.binary_sha256 = self._digest(lines[4])
        self.image_id, self.image_tag = image_id, tag
        return image_id

    def prompt_context(self):
        return (
            '\nNATIVE TENSOR RUNTIME: the Go runtime provides a generic CPU TorchScript executor '
            '/usr/local/bin/torchscript-runner backed by LibTorch 2.0.0. Start it using os/exec with '
            'arguments MODEL_PATH DIM [DIM ...] (positive decimal dimensions). Read one line READY '
            'from stdout after model loading. For each inference, write a file of contiguous little-endian '
            'IEEE float32 tensor values (row-major order, exactly product(dimensions)*4 bytes). '
            'Write its local path followed by newline to the process stdin; read one JSON array of '
            'flattened float32 output values on stdout. Check all errors and process status; QUIT or EOF '
            'closes the process. Stderr is diagnostic only. Use separate pipes, never leak child stdout '
            'into the handler JSON protocol. Keep the child resident across invocations if the original '
            'caches its model. This executor ONLY loads a model and computes tensor forward; it does '
            'not download files, decode images, normalize, select classes or implement benchmark logic.\n')

    def provenance(self):
        if self.profile == 'ffmpeg':
            return {**self._ffmpeg_provenance(), 'validation_resource_profile': {
                'memory_mib': FFMPEG.memory_mib, 'tmpfs_mib': FFMPEG.tmpfs_mib,
                'execution_timeout_seconds': FFMPEG.go_timeout_seconds, 'pids_limit': FFMPEG.pids_limit}}
        return {'native_profile': self.profile, 'torch_version': self.TORCH_VERSION,
                'torch_go_image_id': self.image_id, 'torch_native_source_sha256': self.source_sha256,
                'torch_native_binary_sha256': self.binary_sha256, 'torch_library_sha256': self.library_sha256,
                'validation_resource_profile': dict(self.PROFILE)}

    def _ensure_ffmpeg_image(self):
        if self.image_id is not None:
            return self.image_id
        inspected = subprocess.run([self.docker, 'image', 'inspect', '--format', '{{.Id}}', self.IMAGE],
                                   capture_output=True, text=True, timeout=20, check=False)
        if inspected.returncode:
            # Extract only the standalone executable, not a glibc Python extension.
            script = ("import hashlib, pathlib, zipfile; "
                      "p=next(pathlib.Path('/tmp/wheels').glob('*.whl')); "
                      f"assert hashlib.sha256(p.read_bytes()).hexdigest() == '{self.WHEEL_SHA256}'; "
                      "z=zipfile.ZipFile(p); out=pathlib.Path('/tmp/ffmpeg'); "
                      "out.write_bytes(z.read('imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2')); "
                      "out.chmod(0o755)")
            dockerfile = (
                'FROM python:3.11-alpine AS download\n'
                'RUN python -m pip download --no-cache-dir --no-deps --only-binary=:all: '
                '--platform manylinux2014_x86_64 --dest /tmp/wheels imageio-ffmpeg==0.6.0\n'
                f'RUN python -c "{script}"\n'
                'FROM alpine:3.22\n'
                'COPY --from=download /tmp/ffmpeg /usr/local/bin/ffmpeg\n'
                'RUN /usr/local/bin/ffmpeg -version\n')
            self._run(['build', '--pull=false', '--tag', self.IMAGE, '-'],
                      timeout=600, input=dockerfile)
        image_id = self._run(['image', 'inspect', '--format', '{{.Id}}', self.IMAGE])
        binary_sha256 = self.inspect_binary(image_id)
        self.image_id, self.binary_sha256 = image_id, binary_sha256
        self.image_tag = self.IMAGE
        return self.image_id

    def inspect_binary(self, image):
        result = self._run(['run', '--rm', '--pull=never', '--network=none', '--read-only',
                            '--cap-drop=ALL', '--security-opt=no-new-privileges',
                            '--user=65534:65534', image, 'sh', '-ec',
                            'ffmpeg -version | head -n 1; sha256sum /usr/local/bin/ffmpeg'])
        lines = result.splitlines()
        if len(lines) != 2 or not lines[0].startswith('ffmpeg version 7.0.2'):
            raise RuntimeError('Unexpected FFmpeg version')
        digest = lines[1].split()[0]
        if digest != self.BINARY_SHA256:
            raise RuntimeError('Unexpected FFmpeg executable digest')
        return digest

    def _ffmpeg_reference_dockerfile(self):
        return (f'FROM {self.IMAGE} AS video\nFROM python:3.11-alpine\n'
                'COPY --from=video /usr/local/bin/ffmpeg /usr/local/bin/ffmpeg\n'
                'ENV IMAGEIO_FFMPEG_EXE=/usr/local/bin/ffmpeg\n'
                f'RUN python -m pip install --no-cache-dir --no-binary=imageio-ffmpeg {self.VALIDATOR_REQUIREMENT}\n'
                'RUN python -c "import imageio_ffmpeg, subprocess; '
                'subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), \'-version\'], check=True)"\n')

    def attest_reference(self, image):
        if self.inspect_binary(image) != self.binary_sha256:
            raise RuntimeError('Python and Go FFmpeg binaries differ')

    def _ffmpeg_provenance(self):
        return {'ffmpeg_version': '7.0.2', 'ffmpeg_sha256': self.binary_sha256,
                'ffmpeg_wheel_sha256': self.WHEEL_SHA256, 'video_go_image_id': self.image_id,
                'video_validator_requirement': self.VALIDATOR_REQUIREMENT}
