"""Fixture HTTPS attestata per test provider in rete Docker senza Internet.

L'URL del benchmark non cambia. Un proxy CONNECT consente ai client Go che
rispettano HTTPS_PROXY di leggere unicamente i byte originali con checksum
verificato. Il certificato e' effimero e fidato solo dal container di test.
La fixture non e' equivalente alla latenza del servizio pubblico.
Non usare questo percorso per deployment o profilazione senza integrazione esplicita.
"""
from __future__ import annotations

import ast
import hashlib
import ipaddress
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath

from app.providers.ProviderEnvironment import ProviderEnvironment, ProviderEnvironmentError


class FixtureError(RuntimeError):
    """Fixture non attestabile oppure proxy Docker non avviabile."""


def fixture_metadata(test_code: str, event: dict) -> tuple[str, str] | None:
    """Individua URL e checksum *letterali* originali, senza eseguire input.py."""
    url = event.get("object", {}).get("url") if isinstance(event, dict) else None
    size = event.get("object", {}).get("size") if isinstance(event, dict) else None
    if not isinstance(url, str) or not isinstance(size, str):
        return None
    tree = ast.parse(test_code)
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "expected_checksums"):
            try:
                values = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                return None
            expected = values.get(size) if type(values) is dict else None
            if type(expected) is str and re.fullmatch(r"[a-f0-9]{32}", expected):
                parsed = urllib.parse.urlsplit(url)
                if (parsed.scheme == "https" and parsed.port in (None, 443)
                        and parsed.hostname and parsed.hostname.endswith((".wikimedia.org", ".github.com", ".pytorch.org"))
                        and parsed.username is None and parsed.password is None
                        and not parsed.fragment):
                    return url, expected
    return None


def verified_fixture(url: str, md5: str, *, path: Path | None = None,
                     max_bytes: int = 2_000_000) -> bytes:
    """Non modifica un oracolo SeBS: il byte stream deve avere MD5 originale."""
    if type(md5) is not str or not re.fullmatch(r"[a-f0-9]{32}", md5):
        raise FixtureError("Checksum MD5 originale assente")
    if path is not None:
        local = Path(path).expanduser().resolve()
        if not local.is_file() or local.stat().st_size > max_bytes:
            raise FixtureError("Fixture locale mancante o troppo grande")
        data = local.read_bytes()
    else:
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "SeBS/1.2"})
            with urllib.request.urlopen(request, timeout=25) as response:
                if urllib.parse.urlsplit(response.url).hostname != urllib.parse.urlsplit(url).hostname:
                    raise FixtureError("Redirect HTTP verso host diverso")
                data = response.read(max_bytes + 1)
        except (OSError, TimeoutError) as exc:
            raise FixtureError("Download della fixture originale fallito") from exc
    if not data or len(data) > max_bytes or hashlib.md5(data).hexdigest() != md5:
        raise FixtureError("Fixture diversa dal checksum MD5 del test SeBS originale")
    return data


def verified_refaas_capture(path: Path, source, *, max_bytes: int = 2_000_000) -> tuple[dict, bytes]:
    """Verify a captured HTTPS response against an unchanged original ReFaaS test.

    Capture metadata is not an oracle. Bind to the original source's test,
    verify raw body digest and compare the decoded JSON with the original expected
    body. No extraction to disk and no external network requests.
    """
    from app.validation.ReFaaSCases import ReFaaSCaseExtractor

    def canonical(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)

    try:
        suite = ReFaaSCaseExtractor().prepare(source)
        with zipfile.ZipFile(path) as archive:
            if sorted(archive.namelist()) != ["metadata.json", "response.bin"]:
                raise FixtureError("Unexpected capture archive entries")
            if (archive.getinfo("metadata.json").file_size > 32_768
                    or archive.getinfo("response.bin").file_size > max_bytes):
                raise FixtureError("Capture exceeds size limit")
            meta = json.loads(archive.read("metadata.json"))
            data = archive.read("response.bin")
        if not isinstance(meta, dict) or meta.get("task_id") != suite.task_id:
            raise FixtureError("Capture belongs to another task")
        relative = PurePosixPath(meta["test_path"])
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise FixtureError("Invalid capture test path")
        if relative.parts[0] == "ReDataset":
            relative = PurePosixPath(*relative.parts[1:])
        matches = [t for t in source.tests if t.path == relative.as_posix()]
        if len(matches) != 1:
            raise FixtureError("Original capture test not found")
        test = matches[0]
        if hashlib.sha256(test.content.encode("utf-8")).hexdigest() != meta.get("test_sha256"):
            raise FixtureError("Original test digest mismatch")
        record = json.loads(test.content)
        event = json.loads(record["input"])
        expected = json.loads(record["output"])
        if (event.get("httpMethod") != "GET" or meta.get("method") != "GET"
                or event["queryStringParameters"]["url"] != meta.get("url")
                or type(meta.get("status")) is not int or meta["status"] != 200
                or expected["statusCode"] != meta["status"]):
            raise FixtureError("Capture request/status differs from original test")
        if (not data or type(meta.get("body_size")) is not int
                or meta["body_size"] != len(data)
                or hashlib.sha256(data).hexdigest() != meta.get("body_sha256")):
            raise FixtureError("Captured response digest or size mismatch")
        content_type = meta.get("content_type")
        if (not isinstance(content_type, str)
                or not re.fullmatch(r"application/json(?:; charset=[A-Za-z0-9_-]+)?", content_type, re.I)):
            raise FixtureError("Capture must be JSON")
        if canonical(json.loads(data)) != canonical(json.loads(expected["body"])):
            raise FixtureError("Captured JSON differs from original expected body")
        if not isinstance(meta.get("captured_at"), str) or datetime.fromisoformat(meta["captured_at"]).tzinfo is None:
            raise FixtureError("Capture timestamp missing or not timezone-aware")
        return meta, data
    except (OSError, KeyError, TypeError, ValueError, AttributeError, zipfile.BadZipFile) as exc:
        raise FixtureError("Invalid ReFaaS HTTP capture") from exc


class ProviderHttpFixture:
    """Proxy HTTPS effimero: rete workload Floci o rete interna dedicata."""

    REVIEWED_GET_IDENTITIES = {
        "ReFaaS/f09": (
            "6e8c68409f5e39155b1d6a2e18e423b6f74e60549d1814cf51d7c13d425d9a93",
            "81da411e4500abe6de8b1da27c32eb3eaaec7cb253ac56c12a182d663fc2b568",
            "c510a2b836623d519d83f98f8505cfe0f78abea67f1012eb83ece49cd87791a4",
        ),
    }
    VALIDATION_CPU_CORES = 0.5
    PROFILING_CPU_CORES = 1.0
    MEMORY_LIMIT_MIB = 128

    @property
    def resource_limits(self) -> dict:
        """Requested limits shared by Docker launch and cgroup verification.

        Only audited HTTP profiling/smoke sessions receive the larger quota.
        Ordinary HTTP validation and the existing Floci path are unchanged.
        """
        return {
            "cpu_quota_cores": self.PROFILING_CPU_CORES if self.profile_audit else self.VALIDATION_CPU_CORES,
            "memory_limit_bytes": self.MEMORY_LIMIT_MIB * 1024**2,
        }

    def __init__(self, *, session: ProviderEnvironment | None = None, url: str, data: bytes,
                 docker: str = "docker", content_type: str = "application/octet-stream") -> None:
        if session is not None and not session.host_endpoint:
            raise ProviderEnvironmentError("Sessione provider non avviata")
        if not isinstance(data, bytes) or not data:
            raise ValueError("Fixture vuota")
        parsed = urllib.parse.urlsplit(url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.port not in (None, 443)
                or not re.fullmatch(r"[A-Za-z0-9.-]+", parsed.hostname)
                or parsed.username is not None or parsed.password is not None or parsed.fragment):
            raise ValueError("Solo URL HTTPS validi sono ammessi")
        if not isinstance(content_type, str) or not re.fullmatch(r"[A-Za-z0-9.+/-]+(?:; charset=[A-Za-z0-9_-]+)?", content_type, re.I):
            raise ValueError("Invalid fixture content type")
        self.content_type = content_type
        self.session = session
        self.url = url
        self.data = data
        self.docker = docker
        self.container = "spec2faas-fixture-" + uuid.uuid4().hex[:16]
        self.alias = self.container
        self.network_name = session.network_name if session is not None else self.container + "-net"
        self._network_created = False
        self._temp: tempfile.TemporaryDirectory | None = None
        self.root: Path | None = None
        self._started = False
        self.capture_metadata: dict | None = None
        self._capture_suite = None
        self.profile_audit = False
        self.provider_deployment_audit = False
        self._provider_bridge_identity: dict | None = None
        self._deployment_bridge_ip: str | None = None

    @classmethod
    def from_refaas_capture(cls, path: Path, source, *, docker: str = "docker") -> "ProviderHttpFixture":
        meta, data = verified_refaas_capture(path, source)
        fixture = cls(url=meta["url"], data=data, content_type=meta["content_type"], docker=docker)
        from app.validation.ReFaaSCases import ReFaaSCaseExtractor
        fixture.capture_metadata = meta
        fixture._capture_suite = ReFaaSCaseExtractor().prepare(source)
        return fixture

    def verify_suite(self, suite) -> None:
        """The standalone runtime is authorized only for the captured original suite."""
        if self.session is not None or self._capture_suite is None or suite != self._capture_suite:
            raise FixtureError("HTTP fixture does not match the original validation suite")
        if hashlib.sha256(self.data).hexdigest() != self.capture_metadata["body_sha256"]:
            raise FixtureError("HTTP fixture bytes changed after verification")

    def validation_identity(self) -> dict:
        if self._capture_suite is None or self.capture_metadata is None:
            raise FixtureError("HTTP capture not verified")
        self.verify_suite(self._capture_suite)
        return {
            "type": "refaas_original_https_capture",
            "task_id": self._capture_suite.task_id,
            "candidate_id": self._capture_suite.candidate_id,
            "source_sha256": self._capture_suite.source_sha256,
            "suite_sha256": self._capture_suite.test_sha256,
            # HTTP response status is not the orchestration lifecycle status.
            "http_status": self.capture_metadata["status"],
            **{key: self.capture_metadata[key] for key in (
                "test_path", "test_sha256", "url", "method", "content_type",
                "captured_at", "body_sha256", "body_size")},
            "network_scope": "isolated_non_forwarding_proxy",
        }

    def deployment_case(self, suite, go_sha256):
        """Only a reviewed, unchanged original GET workload may leave the test network."""
        self.verify_suite(suite)
        if self.REVIEWED_GET_IDENTITIES.get(suite.task_id) != (
                suite.source_sha256, suite.test_sha256, go_sha256):
            raise FixtureError("HTTP deployment: reviewed source/test identity required")
        case_id = Path(self.validation_identity()["test_path"]).name
        matches = [case for case in suite.cases if case.case_id == case_id]
        if len(matches) != 1:
            raise FixtureError("HTTP deployment: original captured case missing")
        case = matches[0]
        if (case.args[0].get("httpMethod") != "GET" or
                case.args[0].get("queryStringParameters", {}).get("url") != self.url or
                case.expected.get("statusCode") != 200):
            raise FixtureError("HTTP deployment requires the original successful GET")
        return case

    def attach_serverledge_bridge(self) -> dict:
        """Expose only this non-forwarding fixture on the local default bridge.

        ServerlEdge does not accept a Docker network or bind mount in /create.
        Never attach a validation/profile session to the bridge. The caller
        owns a separate audited smoke session and removes it after /delete.
        """
        if (self.session is not None or not self._started or not self.profile_audit
                or self._capture_suite is None or self._deployment_bridge_ip is not None):
            raise FixtureError("HTTP deployment requires a new audited standalone session")
        self.verify_suite(self._capture_suite)
        result = subprocess.run([self.docker, "network", "inspect", "--format", "{{.Driver}}", "bridge"],
                                capture_output=True, text=True, timeout=15, check=False)
        if result.returncode or result.stdout.strip() != "bridge":
            raise FixtureError("Local Docker default bridge unavailable")
        result = subprocess.run([self.docker, "network", "connect", "bridge", self.container],
                                capture_output=True, text=True, timeout=30, check=False)
        if result.returncode:
            raise FixtureError("Cannot attach owned HTTP proxy to default bridge: " + result.stderr[-500:])
        result = subprocess.run([self.docker, "inspect", "--format",
                                 "{{json .NetworkSettings.Networks.bridge}}", self.container],
                                capture_output=True, text=True, timeout=15, check=False)
        try:
            if result.returncode:
                raise ValueError("inspect failed")
            address = ipaddress.IPv4Address(json.loads(result.stdout)["IPAddress"])
            if address.is_loopback or address.is_unspecified or address.is_multicast or address.is_link_local:
                raise ValueError("invalid bridge address")
        except (ValueError, KeyError, TypeError) as exc:
            raise FixtureError("HTTP proxy bridge IPv4 unavailable") from exc
        self._deployment_bridge_ip = str(address)
        return self.deployment_provenance()

    def deployment_provenance(self) -> dict:
        if not self._started or self.root is None or not self._deployment_bridge_ip:
            raise FixtureError("HTTP deployment bridge not active")
        return {**self.profile_provenance(),
                "network_scope": "serverledge_default_bridge_non_forwarding_fixture",
                "container_network_isolated": False,
                "proxy_endpoint": "http://" + self._deployment_bridge_ip + ":8181",
                "bridge_network": "bridge", "container_name": self.container,
                "public_certificate_sha256": hashlib.sha256((self.root / "cert.pem").read_bytes()).hexdigest(),
                "fixture": self.validation_identity(),
                "temporary_smoke_only": True}

    def deployment_environment(self) -> dict[str, str]:
        endpoint = self.deployment_provenance()["proxy_endpoint"]
        return {"HTTP_PROXY": endpoint, "HTTPS_PROXY": endpoint,
                "http_proxy": endpoint, "https_proxy": endpoint,
                "NO_PROXY": "", "no_proxy": "", "ALL_PROXY": "", "all_proxy": "",
                "SSL_CERT_FILE": "/opt/spec2faas-fixture-cert.pem"}

    @property
    def audit_enabled(self) -> bool:
        return self.profile_audit or self.provider_deployment_audit

    def _provider_inspect(self, *args) -> dict:
        result = subprocess.run([self.docker, *args], capture_output=True, text=True,
                                timeout=15, check=False)
        try:
            if result.returncode:
                raise ValueError("inspect failed")
            value = json.loads(result.stdout)
            if not isinstance(value, list) or len(value) != 1:
                raise ValueError("unexpected inspect response")
            return value[0]
        except (ValueError, TypeError) as exc:
            raise FixtureError("Cannot inspect owned provider HTTPS deployment proxy") from exc

    def attach_provider_bridge(self) -> dict:
        """Extend the existing, audited provider proxy, not the standalone ReFaaS path."""
        if (self.session is None or not self.provider_deployment_audit or self.profile_audit
                or not self._started or self.root is None or self._provider_bridge_identity is not None):
            raise FixtureError("Provider HTTPS deployment requires an audited owned session")
        self.session.verify_deployment_endpoint()
        report = self.session.deployment_network_report
        if report.get("service") != "s3":
            raise FixtureError("Provider HTTPS deployment currently requires S3")
        bridge = self._provider_inspect("network", "inspect", "bridge")
        before = self._provider_inspect("inspect", self.container)
        networks = before["NetworkSettings"]["Networks"]
        if (set(networks) != {self.network_name} or not before["State"]["Running"]
                or bridge.get("Id") != report.get("bridge_id")):
            raise FixtureError("Unexpected provider HTTPS proxy network")
        result = subprocess.run([self.docker, "network", "connect", "--gw-priority=-1", "bridge", self.container],
                                capture_output=True, text=True, timeout=30, check=False)
        if result.returncode:
            raise FixtureError("Cannot attach provider HTTPS proxy: " + result.stderr[-500:])
        after = self._provider_inspect("inspect", self.container)
        attached = after["NetworkSettings"]["Networks"]
        if (set(attached) != {self.network_name, "bridge"} or not after["State"]["Running"]
                or after["Id"] != before["Id"] or after["Image"] != before["Image"]
                or any(networks[self.network_name].get(k) != attached[self.network_name].get(k)
                       for k in ("NetworkID", "IPAddress", "Aliases", "GwPriority", "Gateway"))):
            raise FixtureError("Provider HTTPS proxy attachment changed unexpectedly")
        address = ProviderEnvironment._deployment_bridge_ip(bridge, attached["bridge"])
        self._provider_bridge_identity = {"container_id": after["Id"], "image_id": after["Image"],
            "bridge_id": bridge["Id"], "endpoint": f"http://{address}:8181",
            "private_attachment": attached[self.network_name],
            "public_certificate_sha256": hashlib.sha256((self.root / "cert.pem").read_bytes()).hexdigest(),
            "server_sha256": hashlib.sha256((self.root / "proxy.py").read_bytes()).hexdigest()}
        return self.provider_deployment_provenance()

    def provider_deployment_provenance(self) -> dict:
        """Re-attest both live attachments and the exact replay files before use."""
        identity = self._provider_bridge_identity
        if not identity or not self._started or self.root is None or not self.provider_deployment_audit:
            raise FixtureError("Provider HTTPS deployment proxy not active")
        self.session.verify_deployment_endpoint()
        bridge = self._provider_inspect("network", "inspect", "bridge")
        current = self._provider_inspect("inspect", self.container)
        networks = current["NetworkSettings"]["Networks"]
        if (bridge.get("Id") != identity["bridge_id"] or current["Id"] != identity["container_id"]
                or current["Image"] != identity["image_id"] or not current["State"]["Running"]
                or set(networks) != {self.network_name, "bridge"}
                or networks[self.network_name] != identity["private_attachment"]
                or f"http://{ProviderEnvironment._deployment_bridge_ip(bridge, networks['bridge'])}:8181" != identity["endpoint"]
                or (self.root / "fixture.bin").read_bytes() != self.data
                or (self.root / "url.txt").read_bytes() != self.url.encode()
                or (self.root / "content_type.txt").read_bytes() != self.content_type.encode("ascii")
                or hashlib.sha256((self.root / "proxy.py").read_bytes()).hexdigest() != identity["server_sha256"]
                or hashlib.sha256((self.root / "cert.pem").read_bytes()).hexdigest() != identity["public_certificate_sha256"]):
            raise FixtureError("Provider HTTPS deployment proxy identity changed")
        return {k: v for k, v in identity.items() if k != "private_attachment"} | {
            "container_name": self.container, "provider_container": self.session.container_name,
            "url": self.url, "body_sha256": hashlib.sha256(self.data).hexdigest(),
            "body_md5": hashlib.md5(self.data).hexdigest(), "body_size": len(self.data),
            "requested_limits": self.resource_limits, "temporary_smoke_only": True,
            "network_scope": "serverledge_default_bridge_non_forwarding_fixture"}

    def provider_deployment_environment(self, provenance: dict) -> dict[str, str]:
        endpoint = provenance["endpoint"]
        # The provider SDK uses its own direct, endpoint-restricted transport.
        # Also exclude the emulator IP for ordinary proxy-aware clients.
        floci = urllib.parse.urlsplit(self.session.deployment_environment()["AWS_ENDPOINT_URL"]).hostname
        bypass = f"{floci},floci-aws,localhost,127.0.0.1"
        return {"HTTP_PROXY": endpoint, "HTTPS_PROXY": endpoint,
                "http_proxy": endpoint, "https_proxy": endpoint,
                "NO_PROXY": bypass, "no_proxy": bypass, "ALL_PROXY": "", "all_proxy": "",
                "SSL_CERT_FILE": "/opt/spec2faas-fixture-cert.pem"}

    def start(self) -> "ProviderHttpFixture":
        if self._temp is not None or self._started or self._network_created:
            raise FixtureError("Fixture already active")
        if self.provider_deployment_audit and (self.session is None or self.profile_audit):
            raise FixtureError("Provider deployment audit requires the owned provider session")
        if self.profile_audit and (self.session is not None or self._capture_suite is None):
            raise FixtureError("HTTP profiling audit requires a verified standalone capture")
        try:
            if self.session is None:
                self._network_created = True  # UUID-owned, also clean up a partial start
                result = subprocess.run([self.docker, "network", "create", "--internal",
                                         self.network_name], capture_output=True, text=True, timeout=30)
                if result.returncode:
                    raise FixtureError("Cannot create isolated fixture network: " + result.stderr[-500:])
            return self._start_proxy()
        except BaseException as exc:
            try:
                self.close()
            except Exception as cleanup_error:
                exc.add_note(str(cleanup_error))
            raise

    def _start_proxy(self) -> "ProviderHttpFixture":
        self._temp = tempfile.TemporaryDirectory(prefix="spec2faas_http_fixture_")
        self.root = Path(self._temp.name)
        self.root.chmod(0o755)  # montaggio leggibile dal processo container UID 65534
        server_script = Path(__file__).with_name("ProviderHttpFixtureServer.py")
        for filename, content in (("proxy.py", server_script.read_bytes()),
                                  ("fixture.bin", self.data), ("url.txt", self.url.encode()),
                                  ("content_type.txt", self.content_type.encode("ascii"))):
            target = self.root / filename
            target.write_bytes(content)
            target.chmod(0o644)
        hostname = urllib.parse.urlsplit(self.url).hostname
        result = subprocess.run([
            "openssl", "req", "-x509", "-nodes", "-newkey", "rsa:2048", "-days", "1",
            "-keyout", str(self.root / "key.pem"), "-out", str(self.root / "cert.pem"),
            "-subj", f"/CN={hostname}", "-addext", f"subjectAltName=DNS:{hostname}"
        ], text=True, capture_output=True, timeout=30, check=False)
        if result.returncode:
            self.close()
            raise FixtureError("Certificato temporaneo per fixture non generabile")
        for name in ("key.pem", "cert.pem"):
            (self.root / name).chmod(0o644)  # UID 65534, solo per la durata del test
        limits = self.resource_limits
        cmd = [
            self.docker, "run", "-d", "--rm", "--pull=never", "--name", self.container,
            "--network", self.network_name, "--network-alias", self.alias,
            "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--user=65534:65534", "--pids-limit=32",
            f"--memory={limits['memory_limit_bytes'] // 1024**2}m",
            f"--cpus={limits['cpu_quota_cores']:g}",
            "--mount", f"type=bind,src={self.root},dst=/opt/fixture,readonly",
            *(["--env", "SPEC2FAAS_HTTP_PROFILE_AUDIT=1"] if self.audit_enabled else []),
            "python:3.11-alpine", "python", "-I", "/opt/fixture/proxy.py",
        ]
        try:
            self._started = True  # UUID-owned; remove even on partial start
            launched = subprocess.run(cmd, text=True, capture_output=True, timeout=30)
            if launched.returncode:
                raise FixtureError("Docker non ha avviato il proxy: " + launched.stderr[-500:])
            self._started = True
            # Controllo d'avvio nel container, senza pubblicare una porta host.
            for _ in range(25):
                ready = subprocess.run([
                    self.docker, "exec", self.container, "python", "-c",
                    "import socket;s=socket.create_connection(('127.0.0.1',8181),1);s.close()"
                ], capture_output=True, timeout=5)
                if ready.returncode == 0:
                    if self.audit_enabled:
                        self.successful_responses()
                    return self
                time.sleep(.1)
            raise FixtureError("Proxy HTTPS non in ascolto nel container")
        except BaseException as exc:
            try:
                self.close()
            except Exception as error:
                exc.add_note(str(error))
            raise

    def profile_provenance(self) -> dict:
        if not self.profile_audit or not self._started or self.root is None:
            raise FixtureError("HTTP profiling audit not active")
        result = subprocess.run([self.docker, "inspect", "--format", "{{.Image}}", self.container],
                                capture_output=True, text=True, timeout=15, check=False)
        image = result.stdout.strip()
        if result.returncode or not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
            raise FixtureError("HTTP proxy image identity unavailable")
        return {"image_id": image,
                "server_sha256": hashlib.sha256((self.root / "proxy.py").read_bytes()).hexdigest(),
                "audit": "in_memory_successful_response_counter", "network": self.network_name,
                "control_interface": "proxy_loopback_only",
                "requested_limits": self.resource_limits}

    def successful_responses(self) -> int:
        """Read an in-memory counter on proxy loopback, outside measured windows."""
        if not self.audit_enabled or not self._started:
            raise FixtureError("HTTP response counter not active")
        result = subprocess.run([self.docker, "exec", self.container, "python", "-I", "-c",
            "import socket; s=socket.create_connection(('127.0.0.1',8182),3); "
            "s.settimeout(3); print(s.makefile('rb').readline(64).decode('ascii').strip()); s.close()"],
            capture_output=True, text=True, timeout=10, check=False)
        value = result.stdout.strip()
        if result.returncode or not re.fullmatch(r"[0-9]{1,20}", value):
            raise FixtureError("HTTP profiling counter unavailable or invalid")
        return int(value)

    def workload_docker_args(self) -> list[str]:
        if not self._started or self.root is None:
            raise FixtureError("Proxy HTTP non avviato")
        standalone = (["--network", self.network_name,
                       "--env", f"HTTP_PROXY=http://{self.alias}:8181",
                       "--env", f"http_proxy=http://{self.alias}:8181",
                       "--env", "NO_PROXY=", "--env", "no_proxy=",
                       "--env", "ALL_PROXY=", "--env", "all_proxy=",
                       "--env", "REQUESTS_CA_BUNDLE=/opt/spec2faas-fixture-cert.pem"]
                      if self.session is None else [])
        return standalone + [
            "--env", f"HTTPS_PROXY=http://{self.alias}:8181",
            "--env", f"https_proxy=http://{self.alias}:8181",
            "--env", "SSL_CERT_FILE=/opt/spec2faas-fixture-cert.pem",
            "--mount", (f"type=bind,src={self.root / 'cert.pem'},"
                        "dst=/opt/spec2faas-fixture-cert.pem,readonly"),
        ]

    def close(self) -> None:
        if self._started:
            result = subprocess.run([self.docker, "rm", "-f", self.container],
                           capture_output=True, text=True, timeout=15, check=False)
            if result.returncode and "no such container" not in (result.stderr or "").lower():
                raise FixtureError("Proxy cleanup failed: " + self.container + ": " + (result.stderr or "")[-500:])
            self._started = False
            self._deployment_bridge_ip = None
            self._provider_bridge_identity = None
        if self._network_created:
            result = subprocess.run([self.docker, "network", "rm", self.network_name],
                                    capture_output=True, text=True, timeout=15, check=False)
            if result.returncode and "not found" not in (result.stderr or "").lower():
                raise FixtureError("Fixture network cleanup failed: " + self.network_name)
            self._network_created = False
        if self._temp is not None:
            self._temp.cleanup()
            self._temp = None
            self.root = None

    def __enter__(self) -> "ProviderHttpFixture":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
