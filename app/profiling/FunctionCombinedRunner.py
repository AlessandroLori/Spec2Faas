"""Profilazione congiunta CPU/RAM, RAPL e Scaphandre su uno stesso stream N."""

import hashlib
import json
import math
import statistics
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path
from app.redataset.Models import auxiliary_files_sha256

from app.profiling.ProfilingWorkload import StandaloneWorkload, ProviderWorkload, HttpFixtureWorkload
from app.profiling.EnergyProfiler import RaplMeter, ScaphandreSampler, median_or_none, two_point
from app.profiling.EnergyVariability import sample_statistics, summarize_energy_variability
from app.profiling.FunctionUtilizationRunner import FunctionUtilizationRunner
from app.profiling.UtilizationProfiler import UtilizationSampler, calculate_utilization


class FunctionCombinedRunner(FunctionUtilizationRunner):
    """Conserva le formule validate e misura ogni N una sola volta per replica."""

    MAX_INVOCATIONS = 10_000_000  # Limite per common/per-language (stream JSONL esplicito).
    MAX_TIMER_INVOCATIONS = 1_000_000_000_000  # Nel timer e' solo una salvaguardia.

    def __init__(self, *, rapl: RaplMeter, scaphandre_url: str,
                 sampling_interval_seconds: float = 0.1, timeout_seconds: float = 180.0,
                 go_gomaxprocs: int | None = 2, progress=None, **kwargs) -> None:
        super().__init__(timeout_seconds=timeout_seconds,
                         sampling_interval_seconds=sampling_interval_seconds,
                         go_gomaxprocs=go_gomaxprocs, progress=progress, **kwargs)
        if rapl is None:
            raise ValueError("RAPL e' obbligatorio per la profilazione congiunta")
        if not scaphandre_url:
            raise ValueError("Scaphandre e' obbligatorio per la profilazione congiunta")
        self.rapl = rapl
        self.scaphandre_url = scaphandre_url

    def _scaphandre_preflight(self) -> None:
        """Non avviare campagne se le metriche di processo non sono disponibili."""
        for attempt in range(3):
            try:
                with urllib.request.urlopen(self.scaphandre_url, timeout=5) as response:
                    data = response.read().decode("utf-8", "replace")
            except (OSError, ValueError) as exc:
                raise RuntimeError("Scaphandre Prometheus non raggiungibile") from exc
            if "scaph_process_power_consumption_microwatts" in data:
                return
            if attempt < 2:
                time.sleep(2.5)
        raise RuntimeError("Metriche Scaphandre dei processi assenti dopo 3 tentativi")

    def _measure_combined_long(self, language: str, name: str, directory: Path,
                               cases: list[list], n: int, entry: str,
                               container_id: str, reader, *,
                               timer_seconds: float | None = None, configuration=None,
                               auxiliary=None, guard=None) -> dict:
        """Una sola chiamata docker exec; i tre osservatori la delimitano insieme."""
        path = self._stream(directory, cases, len(cases) if timer_seconds is not None else n)
        idle_pids = self._docker_host_pids(name)
        scaph = ScaphandreSampler(
            self.scaphandre_url, container_id, name,
            host_pids=lambda: self._docker_host_pids(name), exclude_pids=idle_pids,
        )
        auxiliary = auxiliary or {}
        for role, (aux_name, aux_id, aux_reader) in auxiliary.items():
            scaph.add_peer(role, aux_id, aux_name,
                           host_pids=lambda aux_name=aux_name: self._docker_host_pids(aux_name))
        readers = {"application": reader, **{role: info[2] for role, info in auxiliary.items()}}
        samplers = {role: UtilizationSampler(r, interval_seconds=self.sampling_interval_seconds)
                    for role, r in readers.items()}
        scaph_started = False
        started_samplers = []
        completed = False
        timer_metadata: dict = {}
        options = {"configuration": configuration} if configuration is not None else {}
        if guard is not None:
            options["guard"] = guard
        bounds = []
        def execute_workload():
            if auxiliary:
                bounds.append(time.monotonic())
            try:
                if timer_seconds is None:
                    self._call(name, language, path, entry=entry, **options)
                else:
                    timer_metadata.update(self._call_timer(
                        name, language, path, entry=entry, seconds=timer_seconds,
                        max_invocations=n, **options))
            finally:
                if auxiliary:
                    bounds.append(time.monotonic())

        sampled = {}
        try:
            scaph.start()
            scaph_started = True
            for role, sampler in samplers.items():
                sampler.start()
                started_samplers.append(role)
            before = {role: r.snapshot() for role, r in readers.items()}
            energy, _ = self.rapl.measure(execute_workload)
            after = {role: r.snapshot() for role, r in readers.items()}
            completed = True
        finally:
            # Always stop every started observer, even if another one fails.
            failures = []
            active_error = sys.exception()
            for role in started_samplers:
                try:
                    window_args = ({"measurement_window": tuple(bounds),
                                    "boundary_snapshots": (before[role], after[role])}
                                   if completed and auxiliary and len(bounds) == 2 else {})
                    sampled[role] = samplers[role].stop(**window_args)
                except Exception as exc:
                    failures.append(exc)
            try:
                stop_args = ({"measurement_window": tuple(bounds)}
                             if completed and auxiliary and len(bounds) == 2 else {})
                attributed = scaph.stop(**stop_args) if scaph_started else None
            except Exception as exc:
                failures.append(exc)
            finally:
                if failures and active_error is None:
                    raise RuntimeError("Campionatore risorse interrotto") from failures[0]
                if failures and active_error is not None:
                    active_error.add_note("Observer cleanup also failed: " + repr(failures[0]))
        if not completed or (auxiliary and len(bounds) != 2):
            raise RuntimeError("Misurazione congiunta non completata")
        if attributed.get("status") == "sampler_thread_not_stopped":
            raise RuntimeError("Scaphandre non si e' arrestato: misura interrotta")
        actual_n = timer_metadata["invocations"] if timer_seconds is not None else n
        utilization = calculate_utilization(before["application"], after["application"], sampled["application"],
                                            energy.elapsed_s, actual_n, reader.limits)
        aux_results = {}
        peers = scaph.peer_results() if auxiliary else {}
        for role, (_, aux_id, aux_reader) in auxiliary.items():
            aux_results[role] = {"container_id": aux_id, "limits": dict(aux_reader.limits),
                "utilization": calculate_utilization(before[role], after[role], sampled[role],
                    energy.elapsed_s, actual_n, aux_reader.limits, allow_unlimited_cpu=True),
                "scaphandre": peers[role]}
        if auxiliary:
            # Refuse even a non-fatal cgroup OOM during provider profiling.
            for role, resources in [("application", utilization),
                                    *((r, v["utilization"]) for r, v in aux_results.items())]:
                if (resources["memory_events_delta"].get("oom") or 0) > 0:
                    raise RuntimeError("OOM during provider profiling: " + role)
        diagnostics = attributed.get("diagnostics", {})
        self._notify(
            f"Scaphandre {language}: {attributed['status']}; "
            f"campioni associati={diagnostics.get('process_power_matched_samples', 0)}, "
            f"copertura={attributed.get('coverage_fraction', 0):.1%}"
        )
        return {
            "invocations": actual_n,
            "timer": timer_metadata if timer_seconds is not None else None,
            "elapsed_seconds": energy.elapsed_s,
            "rapl_package_gross_j": energy.joules,
            "rapl_package_incremental_estimate_j": None,  # Assegnato dopo il riferimento idle.
            "scaphandre": attributed,
            "utilization": utilization,
            **({"auxiliary": aux_results} if auxiliary else {}),
        }

    def _paired_combined(self, language: str, name: str, directory: Path,
                         cases: list[list], n: int, entry: str,
                         container_id: str, reader, *,
                         timer_seconds: float | None = None) -> tuple[dict, dict, dict]:
        """Mantiene idle-E1-idle-EN-idle; EN include tutti i sensori."""
        before = self.rapl.idle_power()
        short = self._measure_run(language, name, directory, cases, 1, entry,
                                  before, container_id)
        middle = self.rapl.idle_power()
        if timer_seconds is None:
            long = self._measure_combined_long(language, name, directory, cases, n,
                                               entry, container_id, reader)
        else:
            long = self._measure_combined_long(
                language, name, directory, cases, n, entry, container_id, reader,
                timer_seconds=timer_seconds)
        after = self.rapl.idle_power()
        readings = (before, middle, after)
        if not all(math.isfinite(item) and item >= 0 for item in readings):
            raise RuntimeError("Riferimenti idle RAPL non validi")
        one_idle = (before + middle) / 2
        many_idle = (middle + after) / 2
        for point, power in ((short, one_idle), (long, many_idle)):
            point["idle_reference_w"] = power
            point["rapl_package_incremental_estimate_j"] = self._net(
                point["rapl_package_gross_j"], point["elapsed_seconds"], power)
        spread = max(readings) - min(readings)
        unstable = spread > max(3.0, 0.25 * statistics.median(readings))
        baseline = {
            "method": "bracketed_three_idle_windows_per_1_N_pair",
            "before_one_w": before,
            "between_one_and_n_w": middle,
            "after_n_w": after,
            "one_reference_w": one_idle,
            "many_reference_w": many_idle,
            "range_w": spread,
            "idle_three_point_statistics_w": sample_statistics(readings),
            "stability": "needs_validation" if unstable else "nominal",
            "note": "Riferimento idle variabile" if unstable else None,
        }
        return short, long, baseline

    def _auxiliary_readers(self, workload):
        result = {}
        for role, name in workload.auxiliary_containers.items():
            info = self._execute([self.docker, "inspect", "--format", "{{.Id}}", name])
            cid = info.stdout.decode("ascii", "replace").strip()
            if info.returncode or len(cid) != 64 or any(c not in "0123456789abcdef" for c in cid):
                raise RuntimeError("Container ausiliario non identificabile: " + role)
            result[role] = (name, cid, self._reader(name, auxiliary=True))
        return result

    def _paired_provider(self, workload, language, directory, n, auxiliary, *, timer_seconds, policy):
        """One E1 and one continuous EN. No resets inside either window."""
        points, readings = [], []
        for count, duration in ((1, None), (n, timer_seconds)):
            with self.workload_container(workload, language, directory, reset_after=False) as (name, cid, config):
                reader = self._reader(name, expected_memory_bytes=workload.memory_limit_bytes)
                guard = self._provider_resource_guard(reader, auxiliary, workload, policy)
                initial_storage = workload.storage_inventory()
                if points and initial_storage != points[0]["resource_guard"]["storage_initial"]:
                    raise RuntimeError("Provider initial storage differs between E1 and EN")
                initial = guard()
                audit_kind = ("http_response_audit" if isinstance(workload, HttpFixtureWorkload)
                              else workload.audit_role if isinstance(workload,ProviderWorkload) else None)
                audit_before = workload.begin_response_audit() if audit_kind else None
                before = self.rapl.idle_power()
                guard()
                point = self._measure_combined_long(language, name, directory, workload.cases,
                    count, workload.entry, cid, reader, configuration=config, auxiliary=auxiliary,
                    guard=guard, timer_seconds=duration)
                after = self.rapl.idle_power()
                if not all(math.isfinite(v) and v >= 0 for v in (before, after)):
                    raise RuntimeError("Riferimenti idle RAPL non validi")
                idle = (before + after) / 2
                point["idle_reference_w"] = idle
                point["rapl_package_incremental_estimate_j"] = self._net(
                    point["rapl_package_gross_j"], point["elapsed_seconds"], idle)
                final = guard()
                if audit_kind:
                    point[audit_kind] = workload.end_response_audit(audit_before, point["invocations"])
                final_storage = workload.storage_inventory()
                if audit_kind == "s3_read_audit" and final_storage != initial_storage:
                    raise RuntimeError("Generated S3 state changed during measurement")
                point["resource_guard"] = {"initial": initial, "final": final,
                    "storage_initial": initial_storage, "storage_final": final_storage,
                    **({"application_tmp_proof": config.scratch_storage}
                       if config.scratch_storage is not None else {})}
                points.append(point)
                readings.extend((before, after))
        spread = max(readings) - min(readings)
        unstable = spread > max(3.0, 0.25 * statistics.median(readings))
        return points[0], points[1], {"method": "provider_separate_idle_brackets_per_point",
            "before_one_w": readings[0], "after_one_w": readings[1],
            "before_n_w": readings[2], "after_n_w": readings[3],
            "between_one_and_n_w": None,
            "one_reference_w": points[0]["idle_reference_w"],
            "many_reference_w": points[1]["idle_reference_w"], "range_w": spread,
            "idle_four_point_statistics_w": sample_statistics(readings),
            "stability": "needs_validation" if unstable else "nominal",
            "note": "Independent idle brackets; after-window idle includes retained service state."}

    def _calibrate_per_language(self, language: str, name: str, directory: Path,
                                cases: list[list], start_n: int, max_n: int,
                                target_seconds: float, entry: str) -> tuple[int, list[dict]]:
        """Sceglie N con misure reali e una stima progressiva.

        Misura il tempo totale di ciascuno fuori dalle finestre RAPL/Scaphandre.
        """
        n = start_n
        history: list[dict] = []
        while True:
            path = self._stream(directory, cases, n)
            seconds, _ = self._call(name, language, path, entry=entry)
            if not math.isfinite(seconds) or seconds <= 0:
                raise RuntimeError(f"Calibrazione {language}: durata non valida")
            history.append({"language": language, "invocations": n, "seconds": seconds})
            self._notify(f"Calibrazione {language} N={n}: {seconds:.3f} s")
            if seconds >= target_seconds or n >= max_n or target_seconds == 0:
                return n, history
            # Una stima conservativa con margine del 7%, massimo 10x per passo.
            # Non supponiamo che i tempi siano proporzionali a N per N piccoli.
            proposal = math.ceil(n * (target_seconds / seconds) * 1.07)
            n_next = min(max_n, max(n + 1, min(n * 10, proposal)))
            if n_next <= n:
                raise RuntimeError(f"Calibrazione {language}: impossibile progredire")
            n = n_next

    @staticmethod
    def _median_stats(values: list[float | None], minimum: int = 1) -> tuple[float | None, float | None, int]:
        valid = [v for v in values if v is not None]
        return (statistics.median(valid) if len(valid) >= minimum else None,
                statistics.stdev(valid) if len(valid) >= 2 else None,
                len(valid))

    def run(self, *, python_source: Path, go_source: Path, entry: str,
            cases: list[list], invocations: int = 1000,
            max_invocations: int = 1_000_000, repetitions: int = 5,
            min_long_seconds: float = 20.0,
            calibration_mode: str = "common", timer_seconds: float | None = None,
            min_invocations_warning: int = 30,
            validation_suite=None, validation_case_id: str | None = None,
            provider_workload: ProviderWorkload | None = None,
            http_workload: HttpFixtureWorkload | None = None, local_assets=()) -> dict:
        """Calibra N una volta, quindi misura entrambi i linguaggi su una finestra comune."""
        local_assets = tuple(local_assets)
        local_digest = auxiliary_files_sha256(local_assets) if local_assets else None
        if local_assets and (provider_workload is not None or http_workload is not None):
            raise ValueError("Local data assets cannot be mixed with provider profiling")
        if (validation_suite is not None and getattr(validation_suite, "comparator", None) == "sebs_generated_explicit_json"
                and validation_suite.auxiliary_sha256 != local_digest):
            raise ValueError("Profiling local asset digest mismatch")
        if not self._entry.fullmatch(entry) or entry == "main":
            raise ValueError("Entry point invalido")
        if not isinstance(cases, list) or not cases or any(not isinstance(c, list) for c in cases):
            raise ValueError("I casi devono essere array JSON di argomenti")
        if calibration_mode not in ("common", "per-language", "timer"):
            raise ValueError("Modalita' di calibrazione non valida")
        max_allowed = (self.MAX_TIMER_INVOCATIONS if calibration_mode == "timer"
                       else self.MAX_INVOCATIONS)
        if not 2 <= invocations <= max_invocations <= max_allowed:
            raise ValueError(f"Numero di invocazioni fuori range (massimo {max_allowed})")
        if not 1 <= repetitions <= 20:
            raise ValueError("Ripetizioni fuori range")
        if not math.isfinite(min_long_seconds) or min_long_seconds < 0:
            raise ValueError("Durata minima non valida")
        if type(min_invocations_warning) is not int or min_invocations_warning < 2:
            raise ValueError("Soglia avviso invocazioni non valida (minimo 2)")
        if timer_seconds is not None and calibration_mode != "timer":
            raise ValueError("timer_seconds richiede calibration_mode=timer")
        timer_target = (min_long_seconds if timer_seconds is None else timer_seconds) if calibration_mode == "timer" else None
        if timer_target is not None and (not math.isfinite(timer_target) or timer_target <= 0):
            raise ValueError("Durata Timer non valida")
        if timer_target is not None and self.timeout_seconds is not None and timer_target >= self.timeout_seconds:
            raise ValueError("Timer deve essere inferiore al timeout del processo")
        if provider_workload is not None and http_workload is not None:
            raise ValueError("Cloud and HTTP workloads are mutually exclusive")
        shared_workload = provider_workload or http_workload
        workload_key = "http_workload" if http_workload is not None else "provider_workload"
        provider_policy = None
        if shared_workload is not None:
            if self.timeout_seconds is None:
                raise ValueError("Provider profiling: timeout Docker finito obbligatorio")
            if self.docker != shared_workload.docker or entry != shared_workload.entry or cases != shared_workload.cases:
                raise ValueError("Profiling provider workload mismatch")
            provider_policy = shared_workload.admit_continuous(calibration_mode=calibration_mode,
                invocations=invocations, max_invocations=max_invocations, repetitions=repetitions)
        py_code = python_source.read_text(encoding="utf-8")
        go_code = go_source.read_text(encoding="utf-8")
        if not py_code.strip() or not go_code.strip():
            raise ValueError("Sorgente Python o Go vuoto")
        harness = self._validation_harness.read_text(encoding="utf-8")
        if harness.count(self._marker) != 1:
            raise RuntimeError("Marker GoHarness inatteso")
        if shared_workload is not None:
            if (hashlib.sha256(py_code.encode()).hexdigest() != shared_workload.suite.source_sha256
                    or hashlib.sha256(go_code.encode()).hexdigest() != shared_workload.go_sha256):
                raise ValueError("Profiling provider source mismatch")
        environment = self.preflight(images=[]) if shared_workload is not None else self.preflight()
        environment["rapl"] = self.rapl.preflight()
        self._scaphandre_preflight()
        names = {lang: "function-util-" + lang + "-" + uuid.uuid4().hex[:10]
                 for lang in ("python", "go")}
        with tempfile.TemporaryDirectory(prefix="function_combined_") as work:
            root = Path(work)
            folders = {lang: root / lang for lang in names}
            for folder in folders.values():
                folder.mkdir()
            workload = shared_workload or StandaloneWorkload(python_code=py_code, go_code=go_code, go_harness=harness,
                entry=entry, python_image=self.python_image, go_image=self.go_image,
                go_gomaxprocs=self.go_gomaxprocs, compiler=self._compile_go, local_assets=local_assets)
            workload.stage(folders, python_harness=self._python_harness)
            containers = {}
            try:
                self._notify("Preparazione: compilazione Go (fuori dalle misure)")
                workload.compile_go(folders["go"])
                if shared_workload is not None:
                    checked = self._preflight_prepared_workload(workload, folders)
                    preflight_method = checked["method"]
                    auxiliary = self._auxiliary_readers(workload)
                    environment[workload_key] = workload.provenance()
                    environment[workload_key]["profiling_enabled"] = True
                    environment["images"] = list(workload.provenance()["images"].values()) + [workload.provenance()["build_image"]]
                    environment["docker_limits"] = {"cpus": 1, "memory_bytes": workload.memory_limit_bytes}
                    environment["auxiliary_limits"] = {role: r.limits for role, (_, _, r) in auxiliary.items()}
                    if provider_workload is not None and getattr(provider_workload,"audit_role",None):
                        role=provider_workload.audit_role
                        limits = environment["auxiliary_limits"][role]
                        if (limits.get("cpu_quota_cores") != 1 or limits.get("memory_limit_bytes") != 128 * 1024**2):
                            raise RuntimeError("Provider audit proxy cgroup limits mismatch")
                    if http_workload is not None:
                        limits = environment["auxiliary_limits"]["http_fixture"]
                        expected = http_workload.fixture.resource_limits
                        if any(limits.get(key) != value for key, value in expected.items()):
                            raise RuntimeError(f"HTTP proxy cgroup limits mismatch: expected {expected}, observed {limits}")
                else:
                    self._notify("Preparazione: avvio container Python/Go a 1 CPU e 1 GiB")
                    for language, image in (("python", self.python_image), ("go", self.go_image)):
                        containers[language] = self._launch(names[language], folders[language], image)
                    self._notify("Preflight: equivalenza di una chiamata Python/Go")
                    checked = {}
                    for language in names:
                        path = self._stream(folders[language], cases, 1)
                        _, checked[language] = self._call(names[language], language, path,
                                                          entry=entry, capture=True)
                    preflight_method = self._check_profile_preflight(
                        checked["python"]["value"], checked["go"]["value"],
                        validation_suite=validation_suite, validation_case_id=validation_case_id,
                        cases=cases)
                    self._notify(f"Preflight superato: {preflight_method}")
                    readers = {language: self._reader(names[language]) for language in names}
                n = invocations
                calibration = []
                fixed_n = invocations == max_invocations and calibration_mode != "timer"
                n_by_language = {"python": n, "go": n}
                if calibration_mode == "timer":
                    self._notify(
                        f"Timer: durata minima {timer_target:g} s per linguaggio e replica, "
                        f"cap={max_invocations} chiamate; N effettivo registrato da ciascun harness")
                elif fixed_n:
                    self._notify(f"N={n} fissato: calibrazione lunga saltata")
                elif calibration_mode == "per-language":
                    for language in ("python", "go"):
                        chosen, history = self._calibrate_per_language(
                            language, names[language], folders[language], cases,
                            invocations, max_invocations, min_long_seconds, entry)
                        n_by_language[language] = chosen
                        calibration.extend(history)
                    self._notify(
                        f"Calibrazione indipendente: Python N={n_by_language['python']}, "
                        f"Go N={n_by_language['go']}; ripetizioni={repetitions}")
                else:
                    # Unico N per entrambi i linguaggi: il piu' veloce deve
                    # raggiungere la durata minima. Stimiamo il passo da tempi
                    # effettivi, anziche' moltiplicare sempre N per dieci.
                    # I primi campioni includono uno startup quasi fisso: il
                    # tetto 10x evita stime enormi quando N e' ancora piccolo.
                    while True:
                        measurements = []
                        for language in ("python", "go"):
                            path = self._stream(folders[language], cases, n)
                            duration, _ = self._call(names[language], language, path, entry=entry)
                            if not math.isfinite(duration) or duration <= 0:
                                raise RuntimeError(f"Calibrazione {language}: durata non valida")
                            measurements.append(duration)
                        calibration.append({"invocations": n, "python_seconds": measurements[0],
                                            "go_seconds": measurements[1]})
                        self._notify(f"Calibrazione N={n}: Python={measurements[0]:.3f} s, "
                                     f"Go={measurements[1]:.3f} s")
                        fastest_seconds = min(measurements)
                        if fastest_seconds >= min_long_seconds or n >= max_invocations or min_long_seconds == 0:
                            break
                        # Stessa stima adattiva già utilizzata nella modalità
                        # per-language: rapporto dei tempi + margine del 7%.
                        # Nessuna modifica alla quantita' di lavoro misurata:
                        # il nuovo N comune e' verificato con un altro probe.
                        proposal = math.ceil(n * (min_long_seconds / fastest_seconds) * 1.07)
                        n_next = min(max_invocations, max(n + 1, min(n * 10, proposal)))
                        if n_next <= n:
                            raise RuntimeError("Calibrazione common: impossibile progredire")
                        self._notify(f"Calibrazione common: prossimo N stimato={n_next} "
                                     f"(limite={max_invocations})")
                        n = n_next
                    n_by_language = {"python": n, "go": n}
                if calibration_mode != "timer":
                    self._notify(
                        f"Profilazione congiunta: N python={n_by_language['python']}, "
                        f"N go={n_by_language['go']}, ripetizioni={repetitions}")
                else:
                    self._notify(f"Profilazione Timer: {timer_target:g} s per linguaggio, "
                                 f"ripetizioni={repetitions}")
                records = {lang: [] for lang in names}
                for rep in range(repetitions):
                    order = ("python", "go") if rep % 2 == 0 else ("go", "python")
                    for language in order:
                        self._notify(f"Ripetizione {rep + 1}/{repetitions}: {language} "
                                     f"(E1 + {'Timer' if calibration_mode == 'timer' else 'N'} con tutti i sensori)")
                        if shared_workload is not None:
                            short, long, idle = self._paired_provider(workload, language, folders[language],
                                max_invocations, auxiliary, timer_seconds=timer_target, policy=provider_policy)
                        elif calibration_mode == "timer":
                            short, long, idle = self._paired_combined(
                                language, names[language], folders[language], cases,
                                max_invocations, entry, containers[language], readers[language],
                                timer_seconds=timer_target)
                        else:
                            short, long, idle = self._paired_combined(
                                language, names[language], folders[language], cases,
                                n_by_language[language], entry, containers[language], readers[language])
                        actual_n = long["invocations"]
                        if idle["stability"] != "nominal":
                            self._notify(f"Idle RAPL {language} variabile: {idle['range_w']:.2f} W")
                        scaph = long["scaphandre"]
                        attributed = scaph.get("attributed_j")
                        resources = long["utilization"]
                        record = {
                            "repetition": rep + 1, "one": short, "many": long,
                            "idle_bracketing": idle,
                            "actual_invocations": actual_n,
                            "rapl_incremental_j_per_invocation": (
                                two_point(short["rapl_package_incremental_estimate_j"],
                                          long["rapl_package_incremental_estimate_j"], actual_n)
                                if actual_n >= 2 else None),
                            "rapl_gross_j_per_invocation": (
                                two_point(short["rapl_package_gross_j"],
                                          long["rapl_package_gross_j"], actual_n)
                                if actual_n >= 2 else None),
                            "scaphandre_attributed_j_per_invocation": (
                                attributed / actual_n if attributed is not None else None),
                            "resources": resources,
                        }
                        if shared_workload is not None:
                            record["rapl_gross_amortized_j_per_invocation"] = long["rapl_package_gross_j"]/actual_n
                            record["rapl_incremental_amortized_j_per_invocation"] = long["rapl_package_incremental_estimate_j"]/actual_n
                        records[language].append(record)
                        if calibration_mode == "timer":
                            self._notify(
                                f"Timer {language}: invocazioni={actual_n}, "
                                f"tempo ciclo={long['timer']['workload_seconds']:.3f} s, "
                                f"stop={long['timer']['stop_reason']}")
                        if actual_n < min_invocations_warning:
                            self._notify(f"AVVISO: {language} replica {rep+1}, "
                                         f"solo {actual_n} chiamate (<{min_invocations_warning})")
                        self._notify(f"{language}: T={resources['elapsed_seconds']:.3f} s; "
                                     f"CPU={resources['cpu_utilization_of_quota_percent']:.1f}%; "
                                     f"RAM picco={resources['memory_current_peak_sampled_bytes']/1048576:.1f} MiB; "
                                     f"Scaphandre={scaph['status']}")
                summary = {}
                majority = repetitions // 2 + 1
                energy_keys = ("rapl_incremental_j_per_invocation", "rapl_gross_j_per_invocation",
                               "scaphandre_attributed_j_per_invocation")
                resource_keys = ("cpu_seconds_per_invocation", "cpu_utilization_of_quota_percent",
                                 "memory_current_peak_sampled_bytes", "memory_anon_peak_sampled_bytes",
                                 "memory_current_peak_above_baseline_bytes", "wall_seconds_per_invocation",
                                 "cpu_throttled_seconds")
                if shared_workload is not None:
                    resource_keys += ("memory_current_mean_sampled_bytes",)
                for language, rows in records.items():
                    stats = {}
                    for key in energy_keys + resource_keys:
                        values = [row[key] if key in row else row["resources"].get(key)
                                  for row in rows]
                        median, std, valid = self._median_stats(
                            values, minimum=majority if key in energy_keys else 1)
                        stats[key] = median
                        stats[key + "_std"] = std
                        if key in energy_keys:
                            stats[key + "_resolved_repetitions"] = valid
                    if shared_workload is not None:
                        for key in ("rapl_gross_amortized_j_per_invocation", "rapl_incremental_amortized_j_per_invocation"):
                            median, std, valid = self._median_stats([row[key] for row in rows], minimum=majority)
                            stats[key], stats[key+"_std"], stats[key+"_resolved_repetitions"] = median, std, valid
                    stats["rapl_idle_drift_flagged_repetitions"] = sum(
                        row["idle_bracketing"]["stability"] != "nominal" for row in rows)
                    if shared_workload is not None:
                        stats["auxiliary"] = {}
                        for role in auxiliary:
                            details = {}
                            for key in ("cpu_seconds_per_invocation", "cpu_utilization_one_core_percent",
                                        "cpu_utilization_of_quota_percent", "memory_current_mean_sampled_bytes",
                                        "memory_current_peak_sampled_bytes") + (("cpu_throttled_seconds",) if http_workload is not None else ()):
                                vals = [row["many"]["auxiliary"][role]["utilization"].get(key) for row in rows]
                                median, std, valid = self._median_stats(vals)
                                details[key], details[key+"_std"] = median, std
                                details[key+"_resolved_repetitions"] = valid
                            vals = [row["many"]["auxiliary"][role]["scaphandre"].get("attributed_j") for row in rows]
                            vals = [v / row["actual_invocations"] if v is not None else None for v, row in zip(vals, rows)]
                            median, std, valid = self._median_stats(vals, minimum=majority)
                            details["scaphandre_attributed_j_per_invocation"] = median
                            details["scaphandre_attributed_j_per_invocation_std"] = std
                            details["scaphandre_attributed_j_per_invocation_resolved_repetitions"] = valid
                            details["scope"] = "persistent_service_total_not_idle_subtracted"
                            stats["auxiliary"][role] = details
                    stats["repetitions"] = rows
                    summary[language] = stats
                energy_variability = {
                    language: summarize_energy_variability(
                        rows, scaphandre_key="scaphandre")
                    for language, rows in records.items()
                }
                if calibration_mode == "timer":
                    for details in energy_variability.values():
                        details["timer_interpretation"] = (
                            "Il numero di invocazioni EN varia tra repliche; la varianza "
                            "dell'energia EN totale include anche la quantita' di lavoro. "
                            "Per confrontare la ripetibilita' preferire J/invocazione, "
                            "tenendo conto del numero di chiamate registrato per replica.")
                invocation_counts = {language: [row["actual_invocations"] for row in rows]
                                     for language, rows in records.items()}
                quality_warnings = []
                for language, counts in invocation_counts.items():
                    for i, count in enumerate(counts, 1):
                        if count < min_invocations_warning:
                            quality_warnings.append(
                                f"{language}: ripetizione {i} ha solo {count} invocazioni "
                                f"(soglia avviso {min_invocations_warning})")
                        if count < 2:
                            quality_warnings.append(
                                f"{language}: ripetizione {i}, RAPL E1/EN non stimabile per N<2")
                        if calibration_mode == "timer":
                            detail = records[language][i-1]["many"].get("timer") or {}
                            if detail.get("stop_reason") == "invocation_cap_reached":
                                quality_warnings.append(
                                    f"{language}: ripetizione {i}, {detail['stop_reason']} "
                                    f"prima di {timer_target:g} s")
                if shared_workload is not None:
                    for language, stats in summary.items():
                        for role, detail in stats["auxiliary"].items():
                            valid = detail["scaphandre_attributed_j_per_invocation_resolved_repetitions"]
                            if valid != repetitions:
                                quality_warnings.append(f"Scaphandre {language}/{role}: {valid}/{repetitions} valid repetitions")
                audit_role = ("http_fixture" if http_workload is not None else
                              getattr(provider_workload,"audit_role",None) if provider_workload is not None else None)
                if audit_role == "s3_append_audit":
                    quality_warnings.append("Append profiling starts each point from the same seed; output state grows with completed invocations. "
                                            "Python and Go may leave different physical state sizes in Timer mode. "
                                            "Results describe a continuous append workload, not isolated equal-state invocations.")
                if audit_role=="dynamodb_audit" and provider_workload.dynamo_profile.random:
                    quality_warnings.append("DynamoDB UUID profiling starts from the same seed but each completed invocation inserts a fresh row; physical table sizes may differ between languages.")
                if audit_role is not None:
                    for language, rows in records.items():
                        for row in rows:
                            proxy = row["many"]["auxiliary"][audit_role]["utilization"]
                            quota = proxy.get("cpu_utilization_of_quota_percent")
                            throttled = proxy.get("cpu_throttled_seconds")
                            if (quota is not None and quota >= 90) or (throttled is not None and throttled > 0):
                                quality_warnings.append(f"{audit_role} proxy {language} replica {row['repetition']}: CPU quota pressure; inspect throttling and throughput")
                gains = {}
                for key in energy_keys + resource_keys:
                    if key in ("cpu_utilization_of_quota_percent", "cpu_throttled_seconds"):
                        continue
                    p, g = summary["python"][key], summary["go"][key]
                    gains[key] = 100 * (p - g) / p if p is not None and g is not None and p > 0 else None
                # Preserve raw data but do not publish energy gains for the short
                # incomplete or unstable continuous measurements.
                if shared_workload is not None:
                    for key in energy_keys:
                        eligible = all(
                            row["many"]["timer"]["workload_seconds"] >= timer_target
                            and row["actual_invocations"] >= min_invocations_warning
                            and (key == "scaphandre_attributed_j_per_invocation" or
                                 row["idle_bracketing"]["stability"] == "nominal")
                            and row[key] is not None for rows in records.values() for row in rows)
                        if not eligible:
                            gains[key] = None
                return {
                    "schema_version": 1,
                    **({("http_policy" if http_workload is not None else "provider_policy"): provider_policy,
                        ("http_preflight" if http_workload is not None else "provider_preflight"): checked,
                        "energy_gain_quality": "gains_suppressed_when_insufficient_or_unstable",
                        "measurement_scope": {"rapl": ("host_cpu_package_including_http_proxy" if http_workload is not None else "host_cpu_package_including_provider_and_proxy"),
                            "application": "container_cgroup_including_descendants",
                            "auxiliary": "separate_persistent_container_cgroups_and_scaphandre_estimates",
                            "resets_inside_measured_windows": False,
                            "fresh_application_container_per_point": True,
                            "service_reset_before_each_point": http_workload is None,
                            "service_process_restarted_between_points": False,
                            "auxiliary_scaphandre_idle_subtracted": False,
                            "scaphandre_complete_scrapes_within_exec_only": True,
                            "scaphandre_shared_http_scrape": True}}
                        if shared_workload is not None else {}),
                    "kind": "local_combined_function_cpu_memory_energy_comparison",
                    "method": (provider_policy["protocol"] if provider_policy is not None else
                               "timer_variable_N_cgroups_v2_RAPL_two_point_scaphandre"
                               if calibration_mode == "timer" else
                               "single_N_stream_cgroups_v2_RAPL_two_point_scaphandre_same_window"),
                    "definition": "La finestra N comprende docker exec, harness e JSON; compila fuori misura",
                    "preflight_comparison_method": preflight_method,
                    "execution_protocol": {
                        "container_start_inside_energy_window": False,
                        "go_compilation_inside_energy_window": False,
                        "preflight_and_calibration_inside_energy_window": False,
                        "docker_exec_starts_new_process_for_each_E1_and_EN": True,
                        "module_initialization_once_per_process": True,
                        "N_calls_share_one_process": True,
                        **({"resets_and_idle_excluded_from_timer": True, "single_EN_per_replica": True}
                           if provider_policy is not None else {}),
                        "application_state_reset_between_calls_within_N": False,
                        "json_decode_and_encode_per_invocation": True,
                        "inputs_cycle_over_test_cases": True,
                        "note": "Ogni E1/EN include startup processo/harness; il container e' gia' avviato.",
                        "timer_input_protocol": (
                            "template_JSON_in_memoria_decodificato_a_ogni_chiamata"
                            if calibration_mode == "timer" else None),
                        "timer_counts_independent_per_replica": calibration_mode == "timer",
                    },
                    "entry_point": entry,
                    "python_sha256": hashlib.sha256(py_code.encode()).hexdigest(),
                    **({"auxiliary_sha256": local_digest} if local_assets else {}),
                    "go_sha256": hashlib.sha256(go_code.encode()).hexdigest(),
                    "input_sha256": hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
                    "input_cases": len(cases),
                    # In modalita' indipendente non esiste un unico N comune.
                    "invocations_at_long_point": (
                        None if calibration_mode == "timer" else
                        n_by_language["python"] if n_by_language["python"] == n_by_language["go"] else None),
                    "invocations_by_language": (invocation_counts if calibration_mode == "timer"
                                                else n_by_language),
                    "invocations_by_repetition": invocation_counts,
                    "min_invocations_warning": min_invocations_warning,
                    "quality_warnings": quality_warnings,
                    "timer_target_seconds": timer_target,
                    "calibration_mode": calibration_mode,
                    "repetitions": repetitions,
                    "calibration": calibration,
                    "calibration_skipped_fixed_n": fixed_n,
                    "minimum_long_seconds_requested": (
                        timer_target if calibration_mode == "timer" else min_long_seconds),
                    "minimum_long_seconds_met": min(
                        row["many"]["timer"]["workload_seconds"]
                        if calibration_mode == "timer" else row["resources"]["elapsed_seconds"]
                        for language in records for row in records[language]) >= (
                            timer_target if calibration_mode == "timer" else min_long_seconds),
                    "memory_sampling_interval_seconds": self.sampling_interval_seconds,
                    "environment": {**environment, "timeout_docker_seconds": self.timeout_seconds},
                    "summary": summary,
                    "energy_variability": energy_variability,
                    "gain_percent": gains,
                    "energy_gain_percent": {k: gains[k] for k in energy_keys},
                    "limitations": [
                        "RAPL misura il package CPU e include il costo host dei sampler concorrenti; non e' direttamente confrontabile col RAPL v7 senza polling concorrente.",
                        ("RAPL incrementale usa due riferimenti idle distinti per ciascun punto E1/EN; "
                         "l'idle finale include lo stato residuo del servizio; non sottrae precisamente il polling."
                         if shared_workload is not None else
                         "RAPL incrementale usa idle locali prima/tra/dopo E1/EN: l'idle non sottrae precisamente il costo di polling durante EN."),
                        "Scaphandre stima potenza attribuita al processo e la estrapola sui tratti non coperti: non e' energia fisica misurata dal processo.",
                        "CPU/RAM sono contabilizzate nel cgroup Docker; non misurano solo il corpo funzione.",
                        "Picco RAM e' campionato, non il massimo esatto; memory.peak include l'intera vita del container.",
                        "Un solo stream N per replica/linguaggio per i tre sensori; E1 separato e' richiesto dal metodo RAPL.",
                        "Le attivita' di calibrazione, Docker e Go build sono fuori dalle finestre di misura; e' esclusa l'energia degli agenti LLM.",
                        "Con per-language, Python e Go possono usare N differenti; i risultati sono normalizzati per chiamata, ma non hanno la stessa dimensione di stream.",
                        "Con timer, N varia anche tra le repliche: gli input sono template JSON in memoria, nuovamente deserializzati a ogni chiamata, non uno stream pre-generato da disco.",
                        "Timer interrompe il ciclo soltanto al termine della chiamata: una funzione lenta puo' superare la durata richiesta.",
                        "La soglia minima di invocazioni e' soltanto diagnostica, non certifica significativita' statistica.",
                        *(["Provider timer: single continuous EN; no resets during measurement. Resource guard is sampled and does not guarantee absence of OOM or ENOSPC.",
                           "RAPL e' del package CPU host e include Floci e proxy; le stime Scaphandre non si sommano a RAPL. L'energia fisica SSD non e' misurata; eventuale writeback del kernel puo' proseguire dopo EN.",
                           "Floci conserva il processo e puo' conservare allocazioni interne anche dopo il reset logico.",
                           "La RAM riportata include page cache; il guard dello storage persistente distingue le pagine pulite recuperabili.",
                           "Il costo ammortizzato include startup, distinto dalla stima marginale.",
                           "Le snapshot cgroup delimitano docker exec con un piccolo scarto sequenziale fra container.",
                           "I campioni Scaphandre completamente fuori o a cavallo dei bordi di docker exec sono esclusi.",
                           "Le stime Scaphandre dei servizi persistenti sono lorde, non depurate dall'idle.",
                           "La rete e lo storage sono emulati localmente; non equivalgono alle latenze AWS reali."]
                          if provider_workload is not None else []),
                        *(["Generated S3: Python and Go access the same isolated read-only HTTP proxy. Its transport, CPU and latency overhead are part of the measured path; do not compare directly with unaudited direct-Floci profiling.",
                           "Read operation counts are checked in aggregate per E1/EN, with state hashes before and after. Repeated outputs are not individually compared during timing. SDK-specific HEAD counts are recorded separately."] 
                          if provider_workload is not None and getattr(provider_workload,"generated_s3",False) else []),
                        *(["Generated DynamoDB uses the same isolated ordered-audit HTTP proxy for both languages. Its resource and latency overhead is measured separately; direct Floci measurements are not comparable.",
                           "Each point starts with the same seed. Two preflight outputs, the exact successful request sequence, and final table contents are verified; outputs during timing are not individually compared."]
                          if provider_workload is not None and getattr(provider_workload,"generated_dynamo",False) else []),
                        *(["HTTPS requests are served by a local non-forwarding fixture, not the public API.",
                           "RAPL includes the proxy and host; Scaphandre estimates for function and proxy are separate and must not be added to RAPL.",
                           "The proxy stays active across E1/EN, with no mutable storage to reset. Each application point uses a fresh container.",
                           "Original oracle is checked before measurement; repeated outputs are not individually compared during timing.",
                           "For this reviewed one-GET workload, each E1/EN must have exactly one successful proxy response per invocation. Counter increments occur in the proxy, reads outside idle and measured windows; this does not verify each returned application value.",
                           "Inspect proxy CPU quota utilization and throttling before interpreting performance gains."]
                          if http_workload is not None else []),
                    ],
                }
            finally:
                for name in (names.values() if shared_workload is None else ()):
                    try:
                        self._execute([self.docker, "rm", "-f", name], timeout=12)
                    except RuntimeError:
                        pass
