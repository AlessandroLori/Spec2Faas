"""Ambienti cloud emulati e isolati, indipendenti dal dataset e dalla lingua.

Questa componente gestisce soltanto il ciclo di vita dell'emulatore. Non
esegue codice del corpus e non cambia gli oracoli dei test. L'SDK per ciascun
provider resta di competenza di un adattatore separato.
"""

from __future__ import annotations

import ipaddress
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from contextlib import contextmanager


def _audit_worker_program(entry, *, dependencies=(), call=None):
    """Embed trusted standard-library worker modules in the isolated proxy.

    No project mounts or additional imports from the host are needed. Load
    dependencies in order under their standalone names, as before.
    """
    folder = Path(__file__).parent
    parts = []
    if dependencies:
        parts.append("import sys, types\n")
    for module in dependencies:
        source = (folder / (module + ".py")).read_text(encoding="utf-8")
        parts.append(
            f"m = types.ModuleType({module!r})\n"
            "sys.modules[m.__name__] = m\n"
            f"exec({source!r}, m.__dict__)\n"
        )
    parts.append((folder / (entry + ".py")).read_text(encoding="utf-8"))
    if call is not None:
        parts.append(f"\n{call}()")
    return "".join(parts)


def _profile_audit_program(call):
    return _audit_worker_program(
        "ProviderProfileAuditWorker",
        dependencies=("ProviderS3ReadAuditWorker", "ProviderS3AppendAuditWorker",
                      "ProviderDynamoAuditWorker"),
        call=call,
    )


@dataclass(frozen=True, slots=True)
class ProviderSpecification:
    """Configurazione esplicita di un emulatore, senza input shell arbitrari."""

    provider: str
    image: str
    port: int
    health_path: str
    alias: str
    storage_environment: tuple[str, str]

    def __post_init__(self) -> None:
        if (not re.fullmatch(r"[a-z][a-z0-9-]{0,30}", self.provider)
                or not re.fullmatch(r"[a-z][a-z0-9-]{0,30}", self.alias)
                or not re.fullmatch(r"[a-z0-9][a-z0-9./:_-]{1,150}", self.image)
                or not 1024 <= self.port <= 65535
                or not re.fullmatch(r"/[A-Za-z0-9/_-]{1,100}", self.health_path)):
            raise ValueError("Configurazione dell'emulatore non valida")


# La rete/lifecycle e' condivisa; il supporto agli SDK verra' aggiunto per
# servizio. Le voci non garantiscono ancora l'eseguibilita' di benchmark Azure,
# GCP od OCI e non forzano l'avvio di emulatori non richiesti.
FLOCI_PROVIDERS = {
    "aws": ProviderSpecification("aws", "floci/floci:latest", 4566,
                                 "/_floci/health", "floci-aws",
                                 ("FLOCI_STORAGE_MODE", "memory")),
    "azure": ProviderSpecification("azure", "floci/floci-az:latest", 4577,
                                   "/_floci/health", "floci-azure",
                                   ("FLOCI_AZ_STORAGE_MODE", "memory")),
    "gcp": ProviderSpecification("gcp", "floci/floci-gcp:latest", 4588,
                                 "/_floci-gcp/health", "floci-gcp",
                                 ("FLOCI_GCP_STORAGE_MODE", "memory")),
    "oci": ProviderSpecification("oci", "floci/floci-oci:latest", 4599,
                                 "/_floci-oci/health", "floci-oci",
                                 ("FLOCI_OCI_STORAGE_MODE", "memory")),
}


class ProviderEnvironmentError(RuntimeError):
    """Errore infrastrutturale: non attribuibile a Python/Go o al Debugger."""


class ProviderEnvironment:
    """Gestisce un emulatore per sessione con rete Docker e stato indipendenti.

    La rete workload e' interna (senza accesso Internet); la rete di controllo
    separata consente di pubblicare l'endpoint host soltanto su 127.0.0.1.
    Soltanto Floci e' collegato a entrambe. I futuri container Python e Go
    utilizzano esclusivamente la rete workload e il *container_endpoint*.
    Le risorse create vengono eliminate anche in caso di avvio incompleto.
    """

    def __init__(self, *, provider: str = "aws", docker: str = "docker",
                 health_timeout_seconds: float = 30.0, persistent_s3: bool = False) -> None:
        if provider not in FLOCI_PROVIDERS:
            raise ValueError(f"Provider non supportato: {provider}")
        if not docker or not isinstance(docker, str):
            raise ValueError("Eseguibile Docker non valido")
        if not 0 < health_timeout_seconds <= 300:
            raise ValueError("Timeout health non valido")
        if type(persistent_s3) is not bool or (persistent_s3 and provider != "aws"):
            raise ValueError("Persistent S3 requires AWS")
        self.persistent_s3 = persistent_s3
        self.spec = FLOCI_PROVIDERS[provider]
        self.docker = docker
        self.health_timeout_seconds = health_timeout_seconds
        suffix = uuid.uuid4().hex[:16]
        self.network_name = f"spec2faas-provider-net-{suffix}"
        self.control_network_name = f"spec2faas-provider-control-{suffix}"
        self.container_name = f"spec2faas-provider-{self.spec.provider}-{suffix}"
        self.host_endpoint: str | None = None
        self._deployment_endpoint: str | None = None
        self._deployment_service: str | None = None
        self.deployment_network_report: dict | None = None
        self.image_id: str | None = None
        self._network_created = False
        self._control_network_created = False
        self._container_created = False
        self.volume_name = f"spec2faas-provider-data-{suffix}" if persistent_s3 else None
        self._volume_created = False
        self._disk_path = None
        self._disk_device = None
        self._disk_total = None

    @property
    def container_endpoint(self) -> str:
        return f"http://{self.spec.alias}:{self.spec.port}"

    def workload_docker_args(self) -> list[str]:
        """Opzioni da applicare ai futuri runner Python e Go, non al builder.

        Non viene mai fornito un endpoint AWS pubblico. Le opzioni sono
        disponibili solo durante la sessione attiva.
        """
        if not self._network_created or not self._container_created:
            raise ProviderEnvironmentError("Emulatore provider non avviato")
        args = ["--network", self.network_name]
        if self.spec.provider == "aws":
            variables = {
                "AWS_ENDPOINT_URL": self.container_endpoint,
                "AWS_ENDPOINT_URL_S3": self.container_endpoint,
                "AWS_DEFAULT_REGION": "us-east-1",
                "AWS_REGION": "us-east-1",
                "AWS_ACCESS_KEY_ID": "test",
                "AWS_SECRET_ACCESS_KEY": "test",
                "AWS_EC2_METADATA_DISABLED": "true",
                "NO_PROXY": self.spec.alias + ",localhost,127.0.0.1",
            }
            tables = getattr(self, "nosql_tables", {})
            if tables:
                variables["AWS_ENDPOINT_URL_DYNAMODB"] = self.container_endpoint
                variables.update({"NOSQL_STORAGE_TABLE_" + name: table for name, table in tables.items()})
            for name, value in variables.items():
                args.extend(["--env", f"{name}={value}"])
        return args

    # Explicit opt-in for a local ServerlEdge deployment session. Do not use
    # this path in validation/profiling: default bridge is not Internet-isolated.
    _DEPLOYMENT_HEALTH_CODE = """
import json, sys, urllib.request
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
with opener.open(sys.argv[1], timeout=5) as response:
    data = json.loads(response.read(16384))
    if response.status != 200 or data.get('services', {}).get(sys.argv[2]) != 'running':
        raise RuntimeError('Requested Floci service not ready')
    print(json.dumps({'status': response.status, 'version': data.get('version')}))
"""

    @staticmethod
    def _deployment_bridge_ip(bridge: dict, attachment: dict) -> str:
        """Accept only the inspected local default bridge and an RFC1918 IPv4."""
        try:
            if (bridge['Driver'] != 'bridge' or bridge['Scope'] != 'local'
                    or bridge['Options']['com.docker.network.bridge.default_bridge'] != 'true'
                    or attachment['NetworkID'] != bridge['Id']
                    or attachment['GwPriority'] != -1):
                raise ValueError('unexpected bridge or gateway priority')
            address = ipaddress.IPv4Address(attachment['IPAddress'])
            private = any(address in ipaddress.ip_network(cidr) for cidr in
                          ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16'))
            subnets = [ipaddress.ip_network(config['Subnet'])
                       for config in bridge['IPAM']['Config'] if 'Subnet' in config]
            if (not private or not any(address in subnet for subnet in subnets)
                    or str(address) == attachment.get('Gateway')):
                raise ValueError('unexpected bridge IP')
            return str(address)
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderEnvironmentError('Invalid local ServerlEdge bridge attachment') from exc

    def _deployment_host_health(self, service: str) -> dict:
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        deadline = time.monotonic() + min(self.health_timeout_seconds, 10)
        last_error = 'no response'
        while time.monotonic() < deadline:
            try:
                with opener.open(self.host_endpoint + self.spec.health_path, timeout=2) as response:
                    data = json.loads(response.read(16384))
                    if (response.status == 200 and self._health_payload_ready(data, self.spec.provider)
                            and data['services'].get(service) == 'running'):
                        return {'status': 200, 'version': data.get('version')}
                    last_error = 'requested service not ready'
            except (OSError, ValueError, TypeError) as exc:
                last_error = str(exc)
            time.sleep(.2)
        raise ProviderEnvironmentError('Deployment host health failed: ' + last_error)

    def _deployment_network_health(self, network: str, endpoint: str, service: str) -> dict:
        name = self.container_name + '-health-' + uuid.uuid4().hex[:8]
        failure = None
        try:
            result = json.loads(self._docker(
                'run', '--rm', '--pull=never', '--name', name, '--network', network,
                '--memory=128m', '--cpus=0.5', '--cap-drop=ALL',
                '--security-opt=no-new-privileges', '--entrypoint', 'python',
                self.STORAGE_INSPECTOR_IMAGE, '-I', '-c', self._DEPLOYMENT_HEALTH_CODE,
                endpoint + self.spec.health_path, service, timeout=30))
            if not isinstance(result, dict) or result.get('status') != 200:
                raise ProviderEnvironmentError('Invalid deployment network health response')
            return result
        except BaseException as exc:
            failure = exc
            raise
        finally:
            try:
                self._docker('rm', '-f', name, timeout=15)
            except ProviderEnvironmentError as exc:
                if 'no such container' not in str(exc).lower():
                    if failure is None:
                        raise
                    failure.add_note('Deployment health probe cleanup: ' + str(exc))

    def attach_serverledge_bridge(self, *, service: str) -> str:
        """Expose this owned AWS session to local ServerlEdge, only on request.

        The host endpoint must be refreshed before constructing any host SDK
        client. Call before seeding state, or fail closed if the mapping changed.
        An endpoint is returned only after all three health paths pass.
        """
        if self.spec.provider != 'aws' or service not in ('s3', 'dynamodb'):
            raise ProviderEnvironmentError('ServerlEdge deployment supports AWS S3/DynamoDB only')
        if not (self._network_created and self._control_network_created
                and self._container_created and self.host_endpoint):
            raise ProviderEnvironmentError('Provider session not started')
        if self._deployment_endpoint is not None:
            raise ProviderEnvironmentError('Provider session already attached for deployment')
        before_host = self.host_endpoint
        try:
            bridge = json.loads(self._docker('network', 'inspect', 'bridge'))[0]
            if (bridge.get('Driver') != 'bridge' or bridge.get('Scope') != 'local'
                    or bridge.get('Options', {}).get('com.docker.network.bridge.default_bridge') != 'true'):
                raise ProviderEnvironmentError('Expected local default Docker bridge')
            def networks():
                return json.loads(self._docker('inspect', '--format',
                    '{{json .NetworkSettings.Networks}}', self.container_name))
            before = networks()
            if set(before) != {self.network_name, self.control_network_name}:
                raise ProviderEnvironmentError('Unexpected provider networks before deployment')
            health_before = self._deployment_host_health(service)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderEnvironmentError('Invalid provider network inspection') from exc
        try:
            self._docker('network', 'connect', '--gw-priority=-1', 'bridge', self.container_name)
            after = networks()
            if set(after) != set(before) | {'bridge'}:
                raise ProviderEnvironmentError('Unexpected provider networks after deployment attach')
            for network in before:
                if any(before[network].get(key) != after[network].get(key)
                       for key in ('NetworkID', 'IPAddress', 'Gateway', 'GwPriority', 'Aliases')):
                    raise ProviderEnvironmentError('Existing provider network changed')
            ip = self._deployment_bridge_ip(bridge, after['bridge'])
            endpoint = f'http://{ip}:{self.spec.port}'
            self.host_endpoint = f'http://127.0.0.1:{self._host_port()}'
            # Existing state-setup clients may cache the endpoint. Do not allow
            # a changed mapping to silently invalidate one of those clients.
            if self.host_endpoint != before_host:
                raise ProviderEnvironmentError('Host endpoint changed during deployment attach')
            health_host = self._deployment_host_health(service)
            health_private = self._deployment_network_health(self.network_name, self.container_endpoint, service)
            health_bridge = self._deployment_network_health('bridge', endpoint, service)
            self.deployment_network_report = {
                'service': service, 'container': self.container_name, 'image_id': self.image_id,
                'bridge_id': bridge['Id'], 'gateway_priority': -1,
                'host_endpoint': self.host_endpoint, 'private_endpoint': self.container_endpoint,
                'deployment_endpoint': endpoint, 'host_health_before': health_before,
                'host_health_after': health_host, 'private_health': health_private,
                'bridge_health': health_bridge, 'internet_isolated': False,
            }
            self._deployment_endpoint, self._deployment_service = endpoint, service
            return endpoint
        except BaseException as exc:
            # The connect command may have changed state even if it timed out.
            # Close only this owned session, never remove the shared bridge.
            try:
                self.close()
            except Exception as cleanup_error:
                exc.add_note('Deployment attach cleanup: ' + str(cleanup_error))
            raise

    def deployment_environment(self) -> dict[str, str]:
        """Image environment for this checked, temporary deployment only."""
        if not self._container_created or self._deployment_endpoint is None:
            raise ProviderEnvironmentError('No verified ServerlEdge deployment endpoint')
        endpoint = self._deployment_endpoint
        variables = {
            'RELIQ_PROVIDER_DEPLOYMENT_ENDPOINT': endpoint,
            'AWS_ENDPOINT_URL': endpoint, 'AWS_DEFAULT_REGION': 'us-east-1',
            'AWS_REGION': 'us-east-1', 'AWS_ACCESS_KEY_ID': 'test',
            'AWS_SECRET_ACCESS_KEY': 'test', 'AWS_EC2_METADATA_DISABLED': 'true',
            'AWS_ENDPOINT_URL_' + self._deployment_service.upper(): endpoint,
        }
        if self._deployment_service == 'dynamodb':
            tables = getattr(self, 'nosql_tables', {})
            if not tables:
                raise ProviderEnvironmentError('Missing deployment DynamoDB table mappings')
            for logical, physical in tables.items():
                if (not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,63}', logical)
                        or not re.fullmatch(r'spec2faas-provider-[A-Za-z0-9_.-]+', physical)):
                    raise ProviderEnvironmentError('Invalid deployment DynamoDB table mapping')
                variables['NOSQL_STORAGE_TABLE_' + logical] = physical
        return variables

    def verify_deployment_endpoint(self) -> dict[str, str]:
        """Re-attest the live local attachment before a platform invocation."""
        variables = self.deployment_environment()
        report = self.deployment_network_report
        try:
            bridge = json.loads(self._docker('network', 'inspect', 'bridge'))[0]
            details = json.loads(self._docker('inspect', self.container_name))[0]
            networks = details['NetworkSettings']['Networks']
            if (details['State']['Running'] is not True or details['Image'] != self.image_id
                    or bridge['Id'] != report['bridge_id']
                    or set(networks) != {self.network_name, self.control_network_name, 'bridge'}
                    or networks[self.network_name].get('Gateway') not in ('', None)
                    or f"http://{self._deployment_bridge_ip(bridge, networks['bridge'])}:{self.spec.port}"
                        != self._deployment_endpoint
                    or f'http://127.0.0.1:{self._host_port()}' != self.host_endpoint):
                raise ProviderEnvironmentError('Provider deployment attachment changed')
            self._deployment_host_health(self._deployment_service)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderEnvironmentError('Invalid live provider deployment attachment') from exc
        return variables

    def _docker(self, *args: str, timeout: float = 30) -> str:
        try:
            completed = subprocess.run(
                [self.docker, *args], capture_output=True, text=True,
                timeout=timeout, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ProviderEnvironmentError(f"Docker non disponibile: {exc}") from exc
        if completed.returncode:
            raise ProviderEnvironmentError(
                f"Docker {' '.join(args[:2])} fallito: "
                f"{(completed.stderr or completed.stdout)[-600:]}"
            )
        return completed.stdout.strip()

    def _host_port(self) -> int:
        output = self._docker("port", self.container_name, f"{self.spec.port}/tcp")
        # Con -p 127.0.0.1::4566 il daemon assegna una porta libera.
        matches = re.findall(r"(?m)^127\.0\.0\.1:(\d+)\s*$", output)
        if len(matches) != 1:
            raise ProviderEnvironmentError("Mapping su loopback Docker non riconosciuto")
        return int(matches[0])

    def _assert_container_running(self) -> None:
        """Fornisce la causa reale di un exit prematuro, prima di leggere -p.

        `docker run -d` può restituire 0 anche se l'entrypoint termina subito:
        in quel caso Docker non assegna una porta effettiva al container.
        """
        status = self._docker("inspect", "--format", "{{.State.Status}}",
                              self.container_name)
        if status == "running":
            return
        try:
            logs = self._docker("logs", "--tail", "20", self.container_name)
        except ProviderEnvironmentError as exc:
            logs = f"log non disponibile: {exc}"
        raise ProviderEnvironmentError(
            f"Emulatore {self.spec.provider} non avviato: "
            f"stato Docker={status!r}; log={logs[-800:]}"
        )

    DATA_PATH = "/app/data"
    DISK_RESERVE_BYTES = 2 * 1024**3
    DISK_RESERVE_FRACTION = .05

    @staticmethod
    def _filesystem_mount(path: Path) -> tuple[Path, str]:
        """Resolve the host filesystem containing the local Docker volume.

        Docker's private directory can be inaccessible to an unprivileged user;
        use its containing mount point, not an unrelated filesystem in $HOME.
        """
        mounts = []
        for line in Path("/proc/self/mountinfo").read_text().splitlines():
            left, right = line.split(" - ", 1)
            raw = left.split()[4]
            mount = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), raw))
            if path.is_relative_to(mount):
                mounts.append((mount, right.split()[0]))
        if not mounts:
            raise ProviderEnvironmentError("Cannot locate local Docker volume filesystem")
        mount, fs = max(mounts, key=lambda x: len(x[0].parts))
        if fs in {"tmpfs", "ramfs", "devtmpfs"}:
            raise ProviderEnvironmentError("Persistent S3 volume is on a RAM filesystem")
        return mount, fs

    def _prepare_disk_observer(self):
        details = json.loads(self._docker("volume", "inspect", self.volume_name))
        if len(details) != 1 or details[0].get("Name") != self.volume_name or details[0].get("Driver") != "local" or details[0].get("Options"):
            raise ProviderEnvironmentError("Expected an exclusive local Docker volume")
        if (details[0].get("Labels") or {}).get("spec2faas.session") != self.container_name:
            raise ProviderEnvironmentError("Expected an exclusive local Docker volume")
        raw_path = details[0].get("Mountpoint", "")
        path = Path(raw_path)
        if not path.is_absolute():
            raise ProviderEnvironmentError("Invalid Docker volume mountpoint")
        mount, fs = self._filesystem_mount(path)
        # Cross-check the selected filesystem against the actual mounted volume.
        mounts = json.loads(self._docker("inspect", "--format", "{{json .Mounts}}", self.container_name))
        if not any(m.get("Type") == "volume" and m.get("Name") == self.volume_name
                   and m.get("Source") == raw_path and m.get("Destination") == self.DATA_PATH
                   and m.get("RW") is True for m in mounts):
            raise ProviderEnvironmentError("Persistent S3 volume not mounted as requested")
        output = self._docker("exec", self.container_name, "df", "-Pk", self.DATA_PATH)
        fields = output.splitlines()[-1].split()
        if len(fields) != 6:
            raise ProviderEnvironmentError("Cannot verify Docker volume filesystem capacity")
        total, available = int(fields[1])*1024, int(fields[3])*1024
        # When permitted, stat the actual volume rather than its parent mount.
        try:
            os.statvfs(path)
            observed = path
        except OSError:
            observed = mount
        stat = os.statvfs(observed)
        host_total = stat.f_blocks * stat.f_frsize
        host_free = stat.f_bavail * stat.f_frsize
        if (abs(host_total-total) >= 1024 or
                abs(host_free-available) > max(64*1024**2, total//1000)):
            raise ProviderEnvironmentError("Host and Docker volume filesystem do not match; local disk monitoring unavailable")
        self._disk_path = observed
        self._disk_device = os.stat(observed).st_dev
        self._disk_total = host_total
        self.disk_filesystem = fs
        self.disk_snapshot()

    def verify_workload_disk(self, volume_name: str, container_name: str) -> dict:
        """Verify private /tmp uses the same monitored local filesystem as S3.

        Only called before a measured action. Both volumes must share the
        actual device, so the existing host statvfs guard covers both.
        """
        disk = self.disk_snapshot()
        details = json.loads(self._docker("volume", "inspect", volume_name))
        if (len(details) != 1 or details[0].get("Name") != volume_name
                or details[0].get("Driver") != "local" or details[0].get("Options")
                or (details[0].get("Labels") or {}).get("spec2faas.workload") != container_name):
            raise ProviderEnvironmentError("Expected an exclusive local scratch volume")
        raw_path = details[0].get("Mountpoint", "")
        path = Path(raw_path)
        if not path.is_absolute():
            raise ProviderEnvironmentError("Invalid scratch volume mountpoint")
        mount, fs = self._filesystem_mount(path)
        mounts = json.loads(self._docker("inspect", "--format", "{{json .Mounts}}", container_name))
        if not any(m.get("Type") == "volume" and m.get("Name") == volume_name
                   and m.get("Source") == raw_path and m.get("Destination") == "/tmp"
                   and m.get("RW") is True for m in mounts):
            raise ProviderEnvironmentError("Scratch volume not mounted at /tmp")
        try:
            observed_device = os.stat(path).st_dev
        except OSError:
            observed_device = os.stat(mount).st_dev
        fields = self._docker("exec", container_name, "df", "-Pk", "/tmp").splitlines()[-1].split()
        if len(fields) != 6:
            raise ProviderEnvironmentError("Cannot verify scratch filesystem capacity")
        total, available = int(fields[1])*1024, int(fields[3])*1024
        if (fs != self.disk_filesystem or observed_device != self._disk_device
                or abs(total - disk["filesystem_bytes"]) >= 1024
                or abs(available - disk["available_bytes"]) > max(64*1024**2, total//1000)):
            raise ProviderEnvironmentError("Scratch volume is not on the monitored S3 filesystem")
        return {"mode": "persistent_private_volume", "volume": volume_name,
                "mount": "/tmp", "shared_disk_guard": True, "disk": disk}

    def disk_snapshot(self) -> dict:
        """Cheap host statvfs; no Docker exec, S3 listing or write during EN."""
        if not self.persistent_s3 or self._disk_path is None:
            raise ProviderEnvironmentError("Persistent S3 disk observer not prepared")
        stat = os.statvfs(self._disk_path)
        total = stat.f_blocks * stat.f_frsize
        free = stat.f_bavail * stat.f_frsize
        if os.stat(self._disk_path).st_dev != self._disk_device or total != self._disk_total:
            raise ProviderEnvironmentError("Docker volume filesystem changed during measurement")
        reserve = max(self.DISK_RESERVE_BYTES, int(total*self.DISK_RESERVE_FRACTION))
        if free <= reserve:
            raise ProviderEnvironmentError(f"Provider disk safety stop: {free} bytes free, reserve {reserve}")
        if stat.f_files and stat.f_favail < 1024:
            raise ProviderEnvironmentError("Provider disk safety stop: insufficient free inodes")
        return {"filesystem_bytes": total, "available_bytes": free, "reserve_bytes": reserve,
                "filesystem": self.disk_filesystem, "available_inodes": stat.f_favail if stat.f_files else None}

    # Use an existing pipeline image rather than assuming that a minimal
    # Floci image contains find/stat, a shell, or a particular multicall binary.
    STORAGE_INSPECTOR_IMAGE = "python:3.11-alpine"
    _STORAGE_INSPECTOR = """
import json, os, stat, sys

def fail(error):
    raise error

count = total = 0
for directory, _, filenames in os.walk(sys.argv[1], onerror=fail, followlinks=False):
    for filename in filenames:
        if filename.endswith('.s3data'):
            info = os.lstat(os.path.join(directory, filename))
            if not stat.S_ISREG(info.st_mode):
                raise RuntimeError('Non-regular S3 payload file')
            count += 1
            total += info.st_size
print(json.dumps({'objects': count, 'bytes': total}))
"""

    def verify_s3_files(self, inventory: dict) -> dict:
        """Verify actual S3 payload files without copying or reading their data.

        The inspector mounts only the exclusive volume, read-only, with no
        network. It runs after the original oracle, outside measured windows.
        """
        if not self._volume_created or not inventory or inventory.get("objects", 0) <= 0:
            raise ProviderEnvironmentError("Cannot attest disk-backed S3 without original objects")
        image = self._docker("image", "inspect", "--format", "{{.Id}}", self.STORAGE_INSPECTOR_IMAGE)
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
            raise ProviderEnvironmentError("Invalid storage inspector image identity")
        name = self.container_name + "-storage-inspector-" + uuid.uuid4().hex[:8]
        failure = None
        try:
            output = self._docker(
                "run", "--rm", "--pull=never", "--name", name,
                "--network=none", "--read-only", "--user=0:0",
                "--cap-drop=ALL", "--cap-add=DAC_OVERRIDE",
                "--security-opt=no-new-privileges", "--memory=128m", "--pids-limit=32",
                "--mount", f"type=volume,source={self.volume_name},target=/data,readonly,volume-nocopy",
                "--entrypoint", "python", image, "-I", "-c", self._STORAGE_INSPECTOR, "/data", timeout=60)
        except BaseException as exc:
            failure = exc
            raise
        finally:
            # Also remove a possibly still-running inspector on CLI timeout.
            # --rm normally removes it before this explicit cleanup.
            try:
                self._docker("rm", "-f", name, timeout=30)
            except ProviderEnvironmentError as exc:
                if "no such container" not in str(exc).lower():
                    if failure is None:
                        raise
                    failure.add_note("Storage inspector cleanup: " + str(exc))
        try:
            observed = json.loads(output)
        except (ValueError, TypeError) as exc:
            raise ProviderEnvironmentError("Invalid persistent S3 file inventory") from exc
        if (not isinstance(observed, dict)
                or any(type(observed.get(key)) is not int or observed[key] < 0 for key in ("objects", "bytes"))
                or observed["objects"] != inventory["objects"] or observed["bytes"] != inventory["bytes"]):
            raise ProviderEnvironmentError("Persistent S3 file inventory differs from original S3 object inventory: "
                                           f"S3={inventory!r}, files={observed!r}")
        return {"mode": "persistent", "objects": observed["objects"], "payload_file_bytes": observed["bytes"],
                "volume": self.volume_name, "inspection_image_id": image, "disk": self.disk_snapshot()}

    def start(self) -> "ProviderEnvironment":
        if self._network_created or self._control_network_created or self._container_created or self._volume_created:
            raise ProviderEnvironmentError("Sessione provider gia' avviata")
        try:
            self.image_id = self._docker("image", "inspect", "--format", "{{.Id}}",
                                         self.spec.image)
            # I workload si collegano solo alla rete interna: non ottengono
            # una route verso Internet, neppure attraverso la rete di controllo.
            self._docker("network", "create", "--internal", "--driver", "bridge",
                         self.network_name)
            self._network_created = True
            # Docker non rende disponibile -p per container collegati soltanto
            # a un bridge --internal. Pubblicare su una seconda rete bridge,
            # dedicata all'emulatore e mai assegnata ai workload.
            self._docker("network", "create", "--driver", "bridge",
                         self.control_network_name)
            self._control_network_created = True
            storage_flags = []
            if self.persistent_s3:
                self._volume_created = True  # UUID-owned, also clean up a partial launch
                self._docker("volume", "create", "--driver", "local", "--label",
                             f"spec2faas.session={self.container_name}", self.volume_name)
                storage_flags = ["--env", "FLOCI_STORAGE_SERVICES_S3_MODE=persistent",
                                 "--env", f"FLOCI_STORAGE_PERSISTENT_PATH={self.DATA_PATH}",
                                 "--mount", f"type=volume,source={self.volume_name},target={self.DATA_PATH}"]
            if self.persistent_s3:
                self._container_created = True
            self._docker(
                "run", "--detach", "--pull=never", "--name", self.container_name,
                "--network", self.control_network_name,
                "--publish", f"127.0.0.1::{self.spec.port}",
                # Floci usa `chroot --userspec` nell'entrypoint per
                # abbandonare root: servono chroot, setuid e setgid.
                # Non ripristinare tutte le capability e non usare --privileged.
                "--cap-drop=ALL", "--cap-add=SYS_CHROOT",
                "--cap-add=SETUID", "--cap-add=SETGID",
                "--security-opt=no-new-privileges",
                "--memory=1g", "--pids-limit=256",
                "--env", f"{self.spec.storage_environment[0]}={self.spec.storage_environment[1]}",
                *storage_flags,
                self.image_id if self.persistent_s3 else self.spec.image,
            )
            self._container_created = True
            self._docker("network", "connect", "--alias", self.spec.alias,
                         self.network_name, self.container_name)
            self._assert_container_running()
            self.host_endpoint = f"http://127.0.0.1:{self._host_port()}"
            self._wait_healthy()
            if self.persistent_s3:
                self._prepare_disk_observer()
            return self
        except BaseException as exc:
            try:
                self.close()
            except Exception as cleanup_error:
                exc.add_note("Provider cleanup: " + str(cleanup_error))
            raise

    @staticmethod
    def _health_payload_ready(data: object, provider: str) -> bool:
        """Accetta le due varianti documentate del contratto health Floci.

        Floci AWS 2.5.0 puo' restituire `version` e `services`, senza
        `status`/`cloud`. Se presenti, i due campi vanno comunque verificati.
        Non assumiamo che ogni ambiente provider utilizzi S3: i servizi
        richiesti dal benchmark vengono verificati nei rispettivi adattatori.
        """
        if not isinstance(data, dict):
            return False
        services = data.get("services")
        if not isinstance(services, dict) or not any(
            value == "running" for value in services.values()
        ):
            return False
        status = data.get("status")
        if status is not None and status not in ("UP", "up", "ok", "healthy", "ready", "running"):
            return False
        cloud = data.get("cloud")
        if cloud is not None and cloud != provider:
            return False
        if status is None or cloud is None:
            version = data.get("version")
            return isinstance(version, str) and bool(version.strip())
        return True

    def _wait_healthy(self) -> None:
        assert self.host_endpoint is not None
        deadline = time.monotonic() + self.health_timeout_seconds
        last_error = "nessuna risposta"
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(
                    self.host_endpoint + self.spec.health_path, timeout=2,
                ) as response:
                    if response.status == 200:
                        data = json.loads(response.read(16_384))
                        if self._health_payload_ready(data, self.spec.provider):
                            return
                        services = data.get("services") if isinstance(data, dict) else None
                        running = (
                            [name for name, value in services.items() if value == "running"]
                            if isinstance(services, dict) else []
                        )
                        last_error = (
                            f"health JSON non pronto per {self.spec.provider}: "
                            f"status={data.get('status')!r}, "
                            f"cloud={data.get('cloud')!r}, "
                            f"servizi_attivi={running[:5]!r}"
                        ) if isinstance(data, dict) else "health JSON non valido"
                    else:
                        last_error = f"HTTP {response.status}"
            except (OSError, ValueError, urllib.error.URLError) as exc:
                last_error = str(exc)
            time.sleep(0.2)
        raise ProviderEnvironmentError(f"Health di Floci non raggiungibile: {last_error}")

    @contextmanager
    def s3_read_audit(self, *, image, continuous=False, append_fixture=None, append_read_prefixes=None, allow_ranges=False, write_only=False, large_read_objects=None, fixed_write_keys=None, fixed_profile=None):
        """One private per-case proxy; Go cannot reach Floci directly.

        Reuse the normal endpoint alias and SDK unchanged. Only the trusted
        bridge container is dual-homed. Host seeding and snapshots bypass it.
        Append permission is explicit. Continuous append additionally requires
        a protected-listing policy and persistent storage.
        """
        if (self.spec.provider != 'aws' or self._deployment_endpoint
                or not self._container_created or not self.host_endpoint
                or not isinstance(image,str) or not re.fullmatch(r'sha256:[a-f0-9]{64}',image)):
            raise ProviderEnvironmentError('Read audit requires an owned AWS session')
        worker = _audit_worker_program('ProviderS3ReadAuditWorker')
        worker_args = []
        append_profile = continuous and append_fixture is not None
        if fixed_write_keys is not None and (large_read_objects is None or continuous!=(fixed_profile is not None)):
            raise ProviderEnvironmentError('Fixed ExCamera audit requires a matching independent or continuous policy')
        if fixed_profile is not None and fixed_write_keys is None:
            raise ProviderEnvironmentError('Fixed profiling policy requires exact keys')
        if large_read_objects is not None:
            if append_fixture is not None or allow_ranges or write_only or append_read_prefixes is not None:
                raise ProviderEnvironmentError('Large asset audit is a separate read-only contract')
            if continuous and not self.persistent_s3:
                raise ProviderEnvironmentError('Continuous large audit requires persistent S3')
            from app.providers.ProviderS3LargeReadAuditWorker import validate_inventory
            validate_inventory(large_read_objects)
            worker = _audit_worker_program('ProviderS3LargeReadAuditWorker',
                dependencies=('ProviderS3ReadAuditWorker',), call='main')
            worker_args=[json.dumps(large_read_objects,ensure_ascii=True,separators=(',',':'))]
            if fixed_write_keys is not None:
                from app.providers.ProviderS3FixedWriteAuditWorker import validate_outputs
                validate_outputs(large_read_objects,fixed_write_keys)
                worker = _audit_worker_program('ProviderS3FixedWriteAuditWorker',
                    dependencies=('ProviderS3ReadAuditWorker', 'ProviderS3LargeReadAuditWorker'),
                    call='main')
                worker_args.append(json.dumps(fixed_write_keys,ensure_ascii=True,separators=(',',':')))
                if fixed_profile is not None:
                    from app.providers.ProviderS3FixedWriteAuditWorker import validate_profile_policy
                    validate_profile_policy(large_read_objects,fixed_write_keys,fixed_profile)
                    worker_args.append(json.dumps(fixed_profile,ensure_ascii=True,separators=(',',':')))
            elif continuous:worker_args.append('--continuous')
        if write_only and (append_fixture is None or allow_ranges):
            raise ProviderEnvironmentError('Write-only audit requires append validation without ranges')
        if allow_ranges and append_fixture is None:
            raise ProviderEnvironmentError('Range audit requires append validation')
        if (append_read_prefixes is not None) != append_profile:
            raise ProviderEnvironmentError('Continuous append audit requires protected read prefixes')
        if append_fixture is not None:
            from app.providers.GeneratedS3Inputs import validate_fixture,object_bytes
            fixture = validate_fixture(append_fixture)
            initial = {b['name']: {o['key']:len(object_bytes(o)) for o in b['objects']}
                       for b in fixture['buckets']}
            worker_args = [json.dumps(initial,ensure_ascii=True,separators=(',',':'))]
            if append_profile:
                if not self.persistent_s3:
                    raise ProviderEnvironmentError('Continuous append audit requires persistent S3')
                worker = _profile_audit_program('main_append')
                worker_args.append(json.dumps(append_read_prefixes,ensure_ascii=True,separators=(',',':')))
                if write_only:
                    if len(initial)!=1 or any(initial.values()) or append_read_prefixes:
                        raise ProviderEnvironmentError('Continuous write-only audit requires one empty bucket and no listing prefixes')
                    worker_args.append('write-only')
                elif allow_ranges:
                    worker_args.append('allow-ranges')
            else:
                worker = _audit_worker_program('ProviderS3AppendAuditWorker',
                    dependencies=('ProviderS3ReadAuditWorker',), call='main')
                if write_only:
                    if len(initial)!=1 or any(initial.values()):
                        raise ProviderEnvironmentError('Write-only audit requires one empty bucket')
                    worker_args.append('write-only')
                elif allow_ranges:
                    worker_args.append("allow-ranges")
        if continuous and not append_profile and large_read_objects is None:
            if not self.persistent_s3:
                raise ProviderEnvironmentError('Continuous audit requires persistent S3')
            worker = _profile_audit_program('main_read')
        with self._provider_audit(image=image,worker=worker,worker_args=worker_args,
                                  continuous=continuous,append_profile=append_profile,label='s3',fixed_profile=fixed_profile is not None) as audit:
            yield audit

    @contextmanager
    def dynamodb_audit(self, *, image, physical, profile_policy=None):
        if (self.spec.provider != 'aws' or self._deployment_endpoint
                or not self._container_created or not self.host_endpoint
                or not isinstance(image,str) or not re.fullmatch(r'sha256:[a-f0-9]{64}',image)):
            raise ProviderEnvironmentError('DynamoDB audit requires an owned AWS session')
        args=[json.dumps(physical)]
        if profile_policy is not None:
            worker = _profile_audit_program('main_dynamodb')
            args.append(json.dumps(profile_policy,ensure_ascii=True))
        else:
            worker = _audit_worker_program('ProviderDynamoAuditWorker',
                dependencies=('ProviderS3ReadAuditWorker',), call='main')
        with self._provider_audit(image=image,worker=worker,worker_args=args,
                                  continuous=profile_policy is not None,append_profile=False,label='dynamodb') as audit:
            yield audit

    @contextmanager
    def _provider_audit(self, *, image, worker, worker_args, continuous, append_profile, label, fixed_profile=False):
        proxy = self.container_name + '-' + label + '-audit-' + uuid.uuid4().hex[:8]
        disconnected = False
        attempted = False
        failure = None
        try:
            # Remove the direct route from the untrusted workload network.
            self._docker('network','disconnect',self.network_name,self.container_name)
            disconnected = True
            attempted = True
            self._docker('run','--detach','--pull=never','--name',proxy,
                         '--network',self.control_network_name,'--read-only',
                         '--cap-drop=ALL','--security-opt=no-new-privileges',
                         '--memory=128m','--pids-limit=32','--cpus=1','--user','65534:65534',
                         # The local driver defaults to compression, incompatible with one file.
                         '--log-driver','local','--log-opt','max-size=1m','--log-opt','max-file=1',
                         '--log-opt','compress=false',
                         '--entrypoint','python',image,
                         '-I','-u',*(['-B'] if continuous else []),'-c',worker,self.container_name,*worker_args)
            self._docker('network','connect','--alias',self.spec.alias,self.network_name,proxy)
            # Verify the exact set of network attachments, not merely DNS.
            def networks(name):
                return set(json.loads(self._docker('inspect','--format',
                    '{{json .NetworkSettings.Networks}}',name)))
            if (networks(self.container_name) != {self.control_network_name}
                    or networks(proxy) != {self.control_network_name,self.network_name}):
                raise ProviderEnvironmentError(f'Unexpected audited {label.upper()} network topology')
            if f'http://127.0.0.1:{self._host_port()}' != self.host_endpoint:
                raise ProviderEnvironmentError('Control endpoint changed during audit')
            for _ in range(20):
                try:
                    self._docker('exec',proxy,'python','-I','-c',
                        'import socket; socket.create_connection(("127.0.0.1",4566),1).close()',timeout=4)
                    break
                except ProviderEnvironmentError:
                    time.sleep(.1)
            else:
                raise ProviderEnvironmentError(f'{label.upper()} audit worker not ready')

            def read_records():
                running = self._docker('inspect','--format','{{.State.Running}}',proxy)
                if running != 'true':
                    raise ProviderEnvironmentError(f'{label.upper()} audit worker stopped')
                raw = self._docker('logs',proxy,timeout=10)
                if len(raw.encode()) > 256000:
                    raise ProviderEnvironmentError(f'{label.upper()} audit log exceeds bound')
                try:
                    records = [json.loads(line) for line in raw.splitlines()]
                    if any(type(r) is not dict for r in records):
                        raise ValueError('invalid record')
                except ValueError as exc:
                    raise ProviderEnvironmentError(f'Unparseable {label.upper()} audit log') from exc
                if any(r.get('operation') == 'upstream_error' for r in records):
                    raise ProviderEnvironmentError(f'{label.upper()} audit upstream request failed')
                return records
            if continuous:
                def read_counters(*, reset=False):
                    if reset and not append_profile and not fixed_profile and label!='dynamodb':
                        raise ProviderEnvironmentError("Only continuous append audit supports point reset")
                    if self._docker('inspect','--format','{{.State.Running}}',proxy) != 'true':
                        raise ProviderEnvironmentError(f'{label.upper()} continuous audit worker stopped')
                    raw = self._docker('exec',proxy,'python','-I','-c',
                        'import http.client; c=http.client.HTTPConnection("127.0.0.1",4566,timeout=5); c.request('
                        + repr("POST" if reset else "GET") + ',' + repr('/__spec2faas_dynamodb_profile_audit' if label=='dynamodb' else '/__spec2faas_s3_profile_audit') + '); r=c.getresponse(); assert r.status==200; print(r.read(256001).decode())',
                        timeout=10)
                    if len(raw.encode()) > 256000:
                        raise ProviderEnvironmentError(f'{label.upper()} aggregate audit exceeds bound')
                    data = json.loads(raw)
                    if label=='dynamodb':
                        if (type(data) is not dict or set(data)!={'matched','bad','ids'}
                                or type(data.get('matched')) is not int or data.get('bad') is not False
                                or type(data.get('ids')) is not list or len(data['ids'])>4096):
                            raise ProviderEnvironmentError('Invalid DynamoDB continuous audit')
                        return data
                    if (type(data) is not dict or data.get('overflow') is not False
                            or type(data.get('counts')) is not dict or len(data['counts']) > 256
                            or any(type(v) is not int or v < 1 for v in data['counts'].values())):
                        raise ProviderEnvironmentError('Invalid or overflowed S3 aggregate audit')
                    if append_profile:
                        from app.providers.ProviderProfileAuditWorker import MAX_PROFILE_OBJECTS, MAX_PROFILE_BYTES
                        if (not isinstance(data.get('keys_sha256'),str) or not re.fullmatch(r'[a-f0-9]{64}',data['keys_sha256'])
                                or type(data.get('objects')) is not int or not 0 <= data['objects'] <= MAX_PROFILE_OBJECTS
                                or type(data.get('bytes')) is not int or not 0 <= data['bytes'] <= MAX_PROFILE_BYTES):
                            raise ProviderEnvironmentError('Invalid append audit inventory counters')
                        return data
                    return data['counts']
                yield proxy, read_counters
            else:
                yield read_records
        except BaseException as exc:
            failure = exc
            raise
        finally:
            errors = []
            if attempted:
                try:
                    self._docker('rm','-f',proxy,timeout=15)
                except ProviderEnvironmentError as exc:
                    if 'no such container' not in str(exc).lower():
                        errors.append(str(exc))
            if disconnected:
                try:
                    self._docker('network','connect','--alias',self.spec.alias,
                                 self.network_name,self.container_name)
                except ProviderEnvironmentError as exc:
                    errors.append(str(exc))
            if errors:
                message = 'S3 audit cleanup incomplete: ' + '; '.join(errors)
                if failure is not None:
                    failure.add_note(message)
                else:
                    raise ProviderEnvironmentError(message)

    def close(self) -> None:
        errors = []
        def remove(flag, command, absent):
            if not getattr(self, flag):
                return
            try:
                self._docker(*command, timeout=60 if self.persistent_s3 else 15)
            except ProviderEnvironmentError as exc:
                if absent not in str(exc).lower():
                    errors.append(str(exc))
                    return
            setattr(self, flag, False)
        remove("_container_created", ("rm", "-f", *( ("-v",) if self.persistent_s3 else ()), self.container_name), "no such container")
        # Remove the entire exclusive volume, including files not known to S3,
        # temporary parts, journals and metadata. No global prune or host rm.
        remove("_volume_created", ("volume", "rm", self.volume_name), "no such volume")
        remove("_network_created", ("network", "rm", self.network_name), "not found")
        remove("_control_network_created", ("network", "rm", self.control_network_name), "not found")
        self.host_endpoint = None
        self._deployment_endpoint = None
        self._deployment_service = None
        self.image_id = None
        self._disk_path = None
        if errors:
            raise ProviderEnvironmentError("Incomplete provider cleanup for " + self.container_name +
                (" / " + self.volume_name if self.volume_name else "") + ": " + "; ".join(errors))

    def __enter__(self) -> "ProviderEnvironment":
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        try:
            self.close()
        except Exception as cleanup_error:
            if exc_value is None:
                raise
            exc_value.add_note("Provider cleanup: " + str(cleanup_error))
