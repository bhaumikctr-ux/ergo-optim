# SPDX-License-Identifier: Apache-2.0
"""Fork-based pool for parallelizing graph trace.

Public API
----------

::

    parallel_trace.parallel_trace(jobs, parent_rank=0) -> None

A *job* is a ``(callable, kwargs)`` pair, or a
``(callable, kwargs, compiler_args)`` triple: a forked child invokes
``callable(**kwargs)``. The "callable" is typically a torch.compile
wrapper (``capture_backend_model``) so the call drives an FX→HLO trace
into the cache. When a job carries a third element, the child opens a
``scoped_compiler_args`` scope with those concrete neuronx-cc arguments
around the forward, so the backend compiles that graph with its own
arguments (e.g. a different ``-O`` level). The serving framework resolves
the arguments once in the parent and rides them across the fork on the
job; the two-element form leaves the base ``compiler_args`` untouched.

Why fork
--------

Dynamo's frame-eval / guard / code cache and torch_xla's IR tape are
process-global, so trace can't be parallelized within a single process.
``os.fork()`` from the already-fully-initialized parent worker is the
cheapest way to get N independent Dynamo states: the child inherits the
parent's distributed state (rank lists, group registry, model config,
loaded model), so capture-side code looks up rank metadata and module
weights for free. The child only does FX→HLO lowering on synthetic
meta-device inputs — no real gloo collectives are executed, so the
inherited gloo socket is never touched.

Meta swap
---------

After fork, the parent's NRT runtime enters ``NRT_STATE_CHILD`` and
refuses any allocation or deallocation, so the inherited model — whose
parameters live on the neuron device — is unusable. Each child swaps
the *unique set* of underlying nn.Modules across its assigned jobs to
the meta device before running anything. KV caches that are different
views of one underlying buffer (e.g. ``typed_tensor[0]`` /
``typed_tensor[1]`` from ``initialize_kv_cache``) are remapped to a
single shared meta storage, so the capture backend's input-dedup pass
still collapses them to one FX placeholder rather than emitting two
independent ones.

Disable
-------

Setting ``NEURON_LIBTORCH_PARALLEL_TRACE_WORKERS=1`` runs all jobs in a
single forked child, useful for matching the fork code path while
disabling parallelism.
"""

import logging
import os
import shutil
import signal
import tempfile
import time
import traceback
from collections.abc import Callable
from contextlib import ExitStack
from typing import Any, Optional, Union

import torch

from libtorch_neuronx_lite import envs
from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

logger = logging.getLogger(__name__)


# A trace job: a callable and the kwargs that drive its forward pass, plus an
# optional third element carrying the concrete neuronx-cc arguments for that
# graph. The third element rides across the fork so the child compiles the
# graph with its own arguments; it is optional, so an older two-element job
# still works and leaves the base ``compiler_args`` untouched.
Job = Union[
    tuple[Callable[..., Any], dict[str, Any]],
    tuple[Callable[..., Any], dict[str, Any], Optional[list[str]]],
]

_SERVICE_READY = b"1"
_SERVICE_FAILED = b"0"
_PARALLEL_COMPILE_WORKERS_ENV = "NEURON_PARALLEL_COMPILE_WORKERS"
_COMPILE_SERVICE_WORKERS_ENV = "NEURON_COMPILE_SERVICE_WORKERS"
_COMPILE_SERVICE_SOCKET_ENV = "NEURON_COMPILE_SERVICE_SOCKET"
_COMPILE_SERVICE_CLIENT_ONLY_ENV = "NEURON_COMPILE_SERVICE_CLIENT_ONLY"


def _distributed_store_port() -> str | None:
    """Return the initialized default TCPStore port, if one is available."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        return None

    # PyTorch has no public rendezvous endpoint accessor. Its default store
    # and PrefixStore/TCPStore properties are stable in the supported 2.13 ABI.
    try:
        store = dist.distributed_c10d._get_default_store()
    except (AttributeError, KeyError, RuntimeError, ValueError):
        return None

    seen: set[int] = set()
    while store is not None and id(store) not in seen:
        seen.add(id(store))
        try:
            port = getattr(store, "port", None)
        except (AttributeError, KeyError, RuntimeError, ValueError):
            return None
        if port is not None:
            try:
                port_number = int(port)
            except (TypeError, ValueError):
                return None
            if 0 < port_number <= 65535:
                return str(port_number)
            return None

        try:
            store = getattr(store, "underlying_store", None)
        except (AttributeError, KeyError, RuntimeError, ValueError):
            return None

    return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def parallel_trace(
    jobs: list[Job], parent_rank: int = 0, *, native_compile_only: bool = False
) -> None:
    """Run each ``(callable, kwargs)`` job in a forked child.

    Args:
        jobs: list of ``(callable, kwargs)``. Inside each child the call
            is ``callable(**kwargs)``. Legacy capture requires meta tensors;
            native compile-only jobs retain their model/input logical device
            so Dynamo fakeifies both consistently.
        parent_rank: engine-local rank, used to namespace status files
            and tag log records.
        native_compile_only: Keep each child invocation inside Lite's scoped
            native precompile marker. Use this with a ``neuron_native_lite``
            wrapper to run the vendored ``fx_to_neff`` path without
            constructing a Lite Executor or touching NRT in the child.

    The pool size is ``NEURON_LIBTORCH_PARALLEL_TRACE_WORKERS``, capped at
    ``len(jobs)``; setting it to 1 runs all jobs in a single forked child. The
    default is one lane for each vCPU, divided by the local rank count. While
    any lane is pending, the parent logs the pending lanes every
    ``_REAP_HEARTBEAT_S`` seconds, so a stalled lane is named in the log
    instead of producing silence.

    Raises:
        ValueError: if a legacy job's kwargs include a non-meta tensor.
        RuntimeError: if any forked child fails. Other children are
            still waited on first so we don't leak processes.
    """
    if not jobs:
        return

    if not native_compile_only:
        _validate_jobs_on_meta(jobs)

    num_workers = min(envs.NEURON_LIBTORCH_PARALLEL_TRACE_WORKERS, len(jobs))
    logger.info(
        "Parallel trace: jobs=%d, lanes=%d, parent_rank=%d, native_compile_only=%s",
        len(jobs),
        num_workers,
        parent_rank,
        native_compile_only,
    )
    t0 = time.perf_counter()
    _run_pool_fork(
        jobs, parent_rank, num_workers, native_compile_only=native_compile_only
    )
    elapsed = time.perf_counter() - t0
    logger.info(
        "Parallel trace finished: jobs=%d, lanes=%d, %.2fs",
        len(jobs),
        num_workers,
        elapsed,
    )

    if native_compile_only:
        # Flush the reaped lanes' packages (recorded into PrecompileContext by
        # precompile_handoff.install_package) to the on-disk dynamo cache. The
        # parent's compiled-model wrapper then loads them when it re-decorates at
        # warmup and dispatches each bucket, in place of a re-trace.
        try:
            from torch._dynamo.precompile_context import PrecompileContext

            PrecompileContext.save_to_dynamo_cache()
            logger.info("Flushed the lane packages to the dynamo cache.")
        except Exception:   # noqa: BLE001 - a handoff must not break a startup
            logger.warning("The lane package flush failed.", exc_info=True)


# ---------------------------------------------------------------------------
# Pool driver
# ---------------------------------------------------------------------------

def _run_pool_fork(
    jobs: list[Job],
    parent_rank: int,
    num_workers: int,
    *,
    native_compile_only: bool = False,
) -> None:
    """Fork one child per non-empty lane. Each child runs all jobs
    assigned to its lane (in order) and exits. Parent ``waitpid``s and
    reads each child's status file to detect failures.

    Forking once per lane (rather than once per job) amortizes the
    meta-swap cost across the lane's jobs. Callers must not start this pool
    while another thread is already tracing through Dynamo; the native guard
    below serializes PTN compilation state, not arbitrary Dynamo state.
    """
    if not jobs:
        return

    fork_guard = ExitStack()
    ready_pipe = None
    workdir = None
    active_children: dict[int, int] = {}
    try:
        if native_compile_only:
            from libtorch_neuronx_lite.compile.native_backend import (
                _configure_native_cache,
                _configure_native_target,
                _native_compiler_fork_guard,
                _native_compiler_state_exists,
            )

            fork_guard.enter_context(_native_compiler_fork_guard())
            if os.environ.get("NEURON_COMPILE_SERVICE") == "0":
                raise RuntimeError(
                    "native parallel trace requires NEURON_COMPILE_SERVICE"
                )
            if os.environ.get(_COMPILE_SERVICE_CLIENT_ONLY_ENV) == "1":
                raise RuntimeError(
                    "native parallel trace rank parent cannot be client-only"
                )
            if _native_compiler_state_exists():
                raise RuntimeError(
                    "native parallel trace must run before any PTN compiler use "
                    "and cannot reuse compiler state inherited across fork"
                )

            if not os.environ.get(_COMPILE_SERVICE_SOCKET_ENV):
                master_port = (
                    os.environ.get("MASTER_PORT") or _distributed_store_port()
                )
                if not master_port:
                    raise RuntimeError(
                        "native parallel trace requires MASTER_PORT, an initialized "
                        f"TCPStore, or {_COMPILE_SERVICE_SOCKET_ENV}"
                    )
                os.environ[_COMPILE_SERVICE_SOCKET_ENV] = (
                    f"/tmp/neuron_compile_service_{os.getuid()}_{master_port}.sock"
                )

            _configure_native_cache()
            _configure_native_target()

        lanes = _partition_round_robin(jobs, num_workers)
        ready_pipe = os.pipe() if native_compile_only else None
        workdir = tempfile.mkdtemp(prefix=f"trace_pool_rank{parent_rank}_")
        child_pids: dict[int, int] = {}
        result_paths: dict[int, str] = {}
        for lane_idx, lane_jobs in enumerate(lanes):
            if not lane_jobs:
                continue
            rp = os.path.join(workdir, f"lane{lane_idx}.status")
            result_paths[lane_idx] = rp
            pid = os.fork()
            if pid == 0:
                # Child: run target and exit. Use os._exit to skip
                # atexit handlers (which would otherwise try to clean
                # up parent state we still want).
                try:
                    if ready_pipe is not None:
                        os.close(ready_pipe[1])
                        _wait_for_parent_compilation_service(ready_pipe[0])
                    _fork_child_main(
                        lane_idx,
                        parent_rank,
                        lane_jobs,
                        rp,
                        native_compile_only=native_compile_only,
                    )
                    os._exit(0)
                except BaseException:
                    try:
                        with open(rp, "w") as f:
                            f.write("ERROR\n" + traceback.format_exc())
                    except Exception:
                        pass
                    os._exit(1)
            else:
                child_pids[lane_idx] = pid
                active_children[lane_idx] = pid

        service_error: str | None = None
        if ready_pipe is not None:
            read_fd, write_fd = ready_pipe
            os.close(read_fd)
            ready_pipe = None
            ready_state = _SERVICE_FAILED
            # Bracket the service handshake explicitly. It is a blocking
            # connect()/flock()/bind() sequence in the vendored client, so if
            # the parent stalls here it stalls before the reap loop's heartbeat
            # can say anything -- the "starting" line without a matching
            # "ready" line is the only way to tell that apart from a stuck lane.
            logger.info(
                "Parallel trace: starting parent compilation service (lanes=%d)",
                len(child_pids),
            )
            service_t0 = time.monotonic()
            try:
                _initialize_parent_compilation_service()
                ready_state = _SERVICE_READY
                logger.info(
                    "Parallel trace: parent compilation service ready in %.2fs",
                    time.monotonic() - service_t0,
                )
            except Exception as exc:  # noqa: BLE001
                service_error = f"compilation service startup failed: {exc}"
            finally:
                try:
                    os.write(write_fd, ready_state * len(child_pids))
                except BrokenPipeError:
                    pass
                finally:
                    os.close(write_fd)

        # Poll our own lane PIDs so we can early-abort surviving lanes
        # the moment one fails.
        pending = dict(child_pids)  # lane_idx -> pid
        completed: dict[int, tuple[int, int]] = {}  # lane_idx -> (pid, exit_code)
        first_failure = service_error
        if first_failure is not None:
            logger.error("Parallel trace setup failed; aborting lanes: %s", first_failure)

        def _reap(lane_idx: int, pid: int, status_word: int) -> None:
            nonlocal first_failure
            active_children.pop(lane_idx, None)
            exit_code = os.WEXITSTATUS(status_word) if os.WIFEXITED(status_word) else -1
            completed[lane_idx] = (pid, exit_code)
            child_status, child_err = _read_status_file(result_paths[lane_idx])
            if exit_code == 0 and child_status == "OK":
                # HANDOFF: adopt the package this lane recorded, so the parent's
                # save covers the buckets the lane compiled and a warm start
                # does not look up a key nothing wrote.
                try:
                    from libtorch_neuronx_lite.compile import precompile_handoff

                    precompile_handoff.install_package(result_paths[lane_idx])
                except Exception:   # noqa: BLE001 - a retrace beats a failed start
                    logger.warning(
                        "Could not adopt the lane package.", exc_info=True)
            if exit_code != 0 or child_status != "OK":
                msg = (
                    f"lane={lane_idx} pid={pid} exit_code={exit_code} "
                    f"status={child_status} err={child_err}"
                )
                if first_failure is None:
                    first_failure = msg
                    logger.error(
                        "Parallel trace lane failed; aborting siblings: %s", msg
                    )

        loop_start = time.monotonic()
        next_heartbeat = loop_start + _REAP_HEARTBEAT_S
        while pending:
            for lane_idx in list(pending):
                pid = pending[lane_idx]
                try:
                    result_pid, status_word = os.waitpid(pid, os.WNOHANG)
                except ChildProcessError:
                    pending.pop(lane_idx, None)
                    active_children.pop(lane_idx, None)
                    completed[lane_idx] = (pid, -1)
                    if first_failure is None:
                        first_failure = (
                            f"lane={lane_idx} pid={pid} was reaped outside "
                            "parallel trace"
                        )
                    continue
                if result_pid == 0:
                    continue  # still running
                pending.pop(lane_idx, None)
                _reap(lane_idx, pid, status_word)
            if pending and first_failure is None:
                now = time.monotonic()
                if now >= next_heartbeat:
                    next_heartbeat = now + _REAP_HEARTBEAT_S
                    logger.info(
                        "Parallel trace waiting %.0fs: %d/%d lanes pending: %s",
                        now - loop_start,
                        len(pending),
                        len(child_pids),
                        _lane_diagnostics(pending, result_paths),
                    )
            if first_failure is not None and pending:
                # Early abort: SIGTERM remaining children, give them a
                # short grace period to flush their status files, then
                # SIGKILL stragglers so the workdir cleanup can run.
                _abort_remaining(pending, completed, _reap)
                for lane_idx in completed:
                    active_children.pop(lane_idx, None)
                break
            if pending:
                time.sleep(0.1)

        if first_failure is not None:
            raise RuntimeError(
                f"Parallel trace fork failed (rank={parent_rank}): {first_failure}"
            )
    finally:
        if ready_pipe is not None:
            for fd in ready_pipe:
                if fd < 0:
                    continue
                try:
                    os.close(fd)
                except OSError:
                    pass
        try:
            if active_children:
                _abort_remaining(active_children, {}, lambda *_: None)
        finally:
            fork_guard.close()
        if workdir is not None:
            shutil.rmtree(workdir, ignore_errors=True)


_REAP_HEARTBEAT_S = 60.0
"""How often the reap loop logs which lanes are still pending. A stuck
lane otherwise produces no output at all between the "Parallel trace:
jobs=..." line and the harness's own timeout, so there is nothing in the
log naming the lane that stalled."""


def _lane_diagnostics(pending: dict[int, int], result_paths: dict[int, str]) -> str:
    """Describe each still-pending lane: pid, liveness, status-file state.

    ``alive`` comes from ``kill(pid, 0)``; callers only invoke this right
    after a ``WNOHANG`` waitpid returned 0 for the lane, so a signalable
    pid means "running", not "unreaped zombie". A ``.tmp`` status file
    means the child is mid-write: it has opened its result file but has not
    yet renamed it into place.
    """
    parts: list[str] = []
    for lane_idx, pid in sorted(pending.items()):
        try:
            os.kill(pid, 0)
            alive = "alive=yes"
        except ProcessLookupError:
            alive = "alive=no"
        except PermissionError:
            alive = "alive=yes"
        path = result_paths.get(lane_idx)
        if path is None:
            status = "status=no-path"
        elif os.path.exists(path):
            child_status, child_err = _read_status_file(path)
            status = f"status={child_status} err={child_err}"
        elif os.path.exists(path + ".tmp"):
            status = "status=partial"
        else:
            status = "status=absent"
        parts.append(f"lane={lane_idx} pid={pid} {alive} {status}")
    return "; ".join(parts)


_ABORT_GRACE_PERIOD_S = 5.0
"""Time we give SIGTERM'd children to flush their status files before
escalating to SIGKILL. Tracing children spend most of their time inside
torch_xla / Dynamo C extensions that don't always honour SIGTERM
promptly, so escalation is needed to make progress on a real failure;
the grace period is long enough that a child mid-write has time to
finish."""


def _abort_remaining(
    pending: dict[int, int],
    completed: dict[int, tuple[int, int]],
    reap: Callable[[int, int, int], None],
) -> None:
    """Kill the still-running lane children after another lane failed.

    Sends SIGTERM, polls briefly so cooperating children can flush
    their status files, then SIGKILLs stragglers. Reaps every PID
    via the supplied ``reap`` callback so the parent doesn't leave
    zombies behind. Mutates ``pending`` in place.
    """
    for lane_idx, pid in list(pending.items()):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    deadline = time.monotonic() + _ABORT_GRACE_PERIOD_S
    while pending and time.monotonic() < deadline:
        for lane_idx in list(pending):
            pid = pending[lane_idx]
            try:
                result_pid, status_word = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                pending.pop(lane_idx, None)
                completed[lane_idx] = (pid, -1)
                continue
            if result_pid == 0:
                continue
            pending.pop(lane_idx, None)
            reap(lane_idx, pid, status_word)
        if pending:
            time.sleep(0.05)

    # Stragglers — SIGKILL and reap synchronously. Blocking waitpid is
    # safe here: SIGKILL guarantees prompt exit, and we own the PID.
    for lane_idx, pid in list(pending.items()):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            _, status_word = os.waitpid(pid, 0)
        except ChildProcessError:
            pending.pop(lane_idx, None)
            completed[lane_idx] = (pid, -1)
            continue
        pending.pop(lane_idx, None)
        reap(lane_idx, pid, status_word)


def _partition_round_robin(items: list, n: int) -> list[list]:
    """Return n lanes; items round-robin so each lane runs ceil(len/n) jobs."""
    lanes: list[list] = [[] for _ in range(n)]
    for i, item in enumerate(items):
        lanes[i % n].append(item)
    return lanes


# ---------------------------------------------------------------------------
# Per-lane child entrypoint + status I/O
# ---------------------------------------------------------------------------


def _initialize_parent_compilation_service() -> None:
    """Start or join the shared service after every local lane has forked.

    Leave ``NEURON_COMPILE_SERVICE_WORKERS`` absent unless a caller asked for an
    explicit count, so the service sizes its own pool from the vCPU count.
    """
    explicit_workers = envs.explicit_parallel_compile_workers()
    if explicit_workers is not None:
        os.environ.setdefault(_COMPILE_SERVICE_WORKERS_ENV, str(explicit_workers))
    from libtorch_neuronx_lite._compiler import _C as native_c
    from libtorch_neuronx_lite.compile.native_backend import (
        _mark_native_compiler_initialized,
    )

    native_c.ensure_compilation_service()
    _mark_native_compiler_initialized()


def _wait_for_parent_compilation_service(read_fd: int) -> None:
    """Wait for the post-fork parent, then create a bounded PTN client."""
    try:
        state = os.read(read_fd, 1)
    finally:
        os.close(read_fd)
    if state != _SERVICE_READY:
        raise RuntimeError("parent compilation service did not become ready")

    original_workers = os.environ.get(_PARALLEL_COMPILE_WORKERS_ENV)
    original_client_only = os.environ.get(_COMPILE_SERVICE_CLIENT_ONLY_ENV)
    os.environ[_PARALLEL_COMPILE_WORKERS_ENV] = "1"
    os.environ[_COMPILE_SERVICE_CLIENT_ONLY_ENV] = "1"
    try:
        from libtorch_neuronx_lite._compiler import _C as native_c

        native_c.ensure_compilation_service()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("Could not initialize child compilation client") from exc
    finally:
        if original_workers is None:
            os.environ.pop(_PARALLEL_COMPILE_WORKERS_ENV, None)
        else:
            os.environ[_PARALLEL_COMPILE_WORKERS_ENV] = original_workers
        if original_client_only is None:
            os.environ.pop(_COMPILE_SERVICE_CLIENT_ONLY_ENV, None)
        else:
            os.environ[_COMPILE_SERVICE_CLIENT_ONLY_ENV] = original_client_only


def _fork_child_main(
    lane_idx: int,
    parent_rank: int,
    jobs_slice: list[Job],
    result_path: str,
    *,
    native_compile_only: bool = False,
) -> None:
    """Run inside the forked child.

    1. Tag log records with [trace lane=N rank=R] so interleaved output
       is readable.
    2. Set ``NEURON_LIBTORCH_CPU_COMPILE=1`` so meta inputs are accepted.
    3. For legacy capture only, meta-swap the unique underlying nn.Modules
       referenced by this lane's jobs. Native compile-only jobs keep their
       original tensors so Dynamo can fakeify them normally.
    4. Run each job. Legacy capture raises ``CaptureComplete`` after writing
       HLO. Native mode keeps the call inside ``native_precompile()`` so the
       real backend runs direct ``fx_to_neff``, returns placeholders, and never
       touches Lite/NRT in the child.
    5. Write a status file the parent reads after waitpid.
    """
    from libtorch_neuronx_lite.compile.capture_backend import CaptureComplete

    # HANDOFF: what this child inherited from the parent at fork. Only entries
    # recorded after this point are its own and need handing back.
    try:
        from libtorch_neuronx_lite.compile import precompile_handoff

        _handoff_baseline = precompile_handoff.baseline_keys()
    except Exception:   # noqa: BLE001
        _handoff_baseline = set()

    status = "OK"
    err: str | None = None
    failing_job: int | None = None
    try:
        prefix = f"[trace lane={lane_idx} rank={parent_rank}] "

        class _Prefixer(logging.Filter):
            def filter(self, record: logging.LogRecord) -> bool:
                if not getattr(record, "_trace_prefixed", False):
                    record.msg = prefix + str(record.msg)
                    record._trace_prefixed = True  # type: ignore[attr-defined]
                return True

        for h in logging.getLogger().handlers:
            h.addFilter(_Prefixer())

        os.environ["NEURON_LIBTORCH_CPU_COMPILE"] = "1"

        from contextlib import nullcontext

        compile_scope = nullcontext()
        device_scope = nullcontext()
        grad_scope = nullcontext()
        if native_compile_only:
            from libtorch_neuronx_lite.compile.lite_compile_only import (
                lite_compile_only,
            )
            from libtorch_neuronx_lite.compile.native_backend import (
                native_precompile,
            )

            # Placeholder device allocation for the whole trace: factories that
            # run during AOT capture must not touch NRT in a fork child.
            device_scope = lite_compile_only()
            compile_scope = native_precompile()
            # no_grad, not inference_mode: inference tensors are rejected as
            # inputs by StableHLO FakeTensor lowering.
            grad_scope = torch.no_grad()
        else:
            # Legacy capture traces on meta tensors; swap module tensors to
            # meta. (Native keeps originals so Dynamo/AOT can fakeify them.)
            _swap_unique_models_to_meta([model for model, *_ in jobs_slice])

        with grad_scope, device_scope, compile_scope:
            for j_idx, (model, kwargs, *rest) in enumerate(jobs_slice):
                failing_job = j_idx
                # rest[0], when present, is the concrete compiler_args for this
                # graph; None (or a two-element job) leaves the base untouched.
                job_compiler_args = rest[0] if rest else None
                try:
                    with scoped_compiler_args(job_compiler_args):
                        model(**kwargs)
                except CaptureComplete:
                    # Successful legacy trace — capture backend signals "done"
                    # this way after writing the HLO.
                    pass
            failing_job = None
    except BaseException as e:
        status = "ERROR"
        err = (
            f"job_index={failing_job}\n{e}\n{traceback.format_exc()}"
            if failing_job is not None
            else f"{e}\n{traceback.format_exc()}"
        )

    tmp_path = result_path + ".tmp"
    # HANDOFF: the entries Dynamo recorded for this lane die with os._exit, so
    # write them beside the status file for the parent to pick up.
    try:
        from libtorch_neuronx_lite.compile import precompile_handoff

        precompile_handoff.export_package(result_path, _handoff_baseline)
    except Exception:   # noqa: BLE001 - a lane must not fail over its package
        logger.warning("Could not hand over the lane package.", exc_info=True)

    with open(tmp_path, "w") as f:
        f.write(f"{status}\n")
        if err:
            f.write(err)
    os.rename(tmp_path, result_path)


def _read_status_file(path: str) -> tuple[str, str | None]:
    if not os.path.exists(path):
        return ("ERROR", "no status file written")
    with open(path) as f:
        content = f.read()
    if not content:
        return ("ERROR", "empty status file")
    lines = content.split("\n", 1)
    return (lines[0].strip(), lines[1] if len(lines) > 1 else None)


# ---------------------------------------------------------------------------
# Pre-fork input validation
# ---------------------------------------------------------------------------


def _validate_jobs_on_meta(jobs: list[Job]) -> None:
    """Fail fast if any kwargs tensor is not on the meta device.

    The capture backend would catch a non-meta input later
    (``compile/backend.py::_validate_inputs_on_device``), but only after
    fork — by which point a NRT_STATE_CHILD allocation will have already
    crashed the child. Raising here keeps the diagnostic local to the
    call site that built the inputs, and names the offending kwarg path
    so locating the leak doesn't require bisection.
    """
    for j_idx, (_, kwargs, *_rest) in enumerate(jobs):
        for path, t in _walk_tensors(kwargs):
            if t.device.type != "meta":
                raise ValueError(
                    f"parallel_trace.parallel_trace: jobs[{j_idx}] kwarg "
                    f"{path!r} is on device {t.device} (expected meta) "
                    f"shape={tuple(t.shape)} dtype={t.dtype}. Build "
                    f"synthetic inputs with device='meta' before passing "
                    f"them to parallel_trace."
                )


def _walk_tensors(obj: Any, path: str = ""):
    """Yield ``(path, tensor)`` pairs for every ``torch.Tensor``
    reachable from ``obj`` via dict / list / tuple / dataclass-like
    attributes. ``path`` is a dotted/bracketed accessor ("a.b[3].c")
    so the validator's error message can name the offending field.
    """
    if isinstance(obj, torch.Tensor):
        yield path, obj
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            sep = "" if not path else "."
            yield from _walk_tensors(v, f"{path}{sep}{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _walk_tensors(v, f"{path}[{i}]")
        return
    # Dataclass-like (e.g. AttentionMetadata). Skip primitives, modules,
    # and anything without a sensible __dict__.
    if hasattr(obj, "__dict__") and not isinstance(obj, torch.nn.Module):
        type_name = type(obj).__name__
        for k, v in vars(obj).items():
            sep = "" if not path else "."
            yield from _walk_tensors(v, f"{path}{sep}<{type_name}>.{k}")


# ---------------------------------------------------------------------------
# Meta swap — move inherited models to meta inside the child without
# freeing the parent's neuron-device storage (NRT_STATE_CHILD forbids
# deallocations).
# ---------------------------------------------------------------------------


def _swap_unique_models_to_meta(models: list[Any]) -> None:
    """Apply ``_swap_to_meta_no_free`` to each unique underlying nn.Module
    referenced by ``models``. Sibling torch.compile wrappers sharing the
    same ``_orig_mod`` get swapped exactly once.
    """
    seen: set[int] = set()
    for m in models:
        underlying = _underlying_module(m)
        if underlying is None or id(underlying) in seen:
            continue
        if not isinstance(underlying, torch.nn.Module):
            continue
        seen.add(id(underlying))
        _swap_to_meta_no_free(underlying)


def _swap_to_meta_no_free(module: torch.nn.Module) -> None:
    """Replace every parameter, buffer, and tensor-valued attribute in
    ``module`` (recursive) with a meta-device counterpart, *without
    freeing* the original neuron storage.

    ``nn.Module.to("meta")`` would re-assign each parameter via ``_apply``,
    which decrements the refcount of the old neuron-device tensor. When
    that refcount hits zero, ``nrt_tensor_free`` runs — and fails in
    NRT_STATE_CHILD. We keep the originals alive in a module-level list
    so destructors don't fire until child exit.

    Beyond parameters/buffers, this also swaps plain tensor attributes
    (``__dict__`` entries that are torch.Tensor) — KV caches like
    ``self.k_cache`` / ``self.v_cache`` are bound this way via
    ``bind_kv_cache`` and live on the runtime device.

    Storage-identity preservation: when two attribute slots reference
    different views over the *same* underlying storage (the typical KV
    cache pattern: ``typed_tensor[0]`` / ``typed_tensor[1]`` both come
    from a shared raw buffer in ``initialize_kv_cache``), the meta
    replacements must also share storage. The capture backend's input
    dedup (``compile/backend.py::_detect_duplicate_inputs``) keys on
    ``(id(untyped_storage), storage_offset, shape, stride, dtype)``,
    so any two slots with that same key collapse to a single FX
    placeholder. If we were to allocate a fresh meta storage per slot,
    those keys would diverge — placeholder count balloons (e.g. KV
    caches go from 12 → 24 in GPT-OSS-20B), HBM usage doubles, and the
    HLO verifier rejects the graph.

    The ``storage_to_meta`` cache below maps each unique source storage
    to a single meta storage; per-slot meta tensors are then constructed
    as views over that storage matching the source's offset / shape /
    stride / dtype. ``id_to_meta`` further dedupes by Python identity.
    """
    storage_to_meta: dict[int, torch.UntypedStorage] = {}
    id_to_meta: dict[int, torch.Tensor] = {}

    def _replacement_for(src: torch.Tensor) -> torch.Tensor:
        cached = id_to_meta.get(id(src))
        if cached is not None:
            return cached
        storage_id = id(src.untyped_storage())
        meta_storage = storage_to_meta.get(storage_id)
        if meta_storage is None:
            meta_storage = torch.UntypedStorage(
                src.untyped_storage().nbytes(), device="meta"
            )
            storage_to_meta[storage_id] = meta_storage
        repl = torch.empty(0, dtype=src.dtype, device="meta").set_(
            meta_storage,
            src.storage_offset(),
            src.shape,
            src.stride(),
        )
        id_to_meta[id(src)] = repl
        # Hold a strong reference to the source so its storage survives
        # until child exit (no nrt_tensor_free calls).
        _META_PARAM_KEEPALIVE.append(src)
        return repl

    for submod in module.modules():
        for name, param in list(submod._parameters.items()):
            if param is None or param.device.type == "meta":
                continue
            meta_t = _replacement_for(param)
            submod._parameters[name] = torch.nn.Parameter(
                meta_t, requires_grad=param.requires_grad
            )
        for name, buf in list(submod._buffers.items()):
            if buf is None or buf.device.type == "meta":
                continue
            submod._buffers[name] = _replacement_for(buf)
        # Plain tensor attributes (e.g. k_cache / v_cache bound after
        # initialize_kv_cache). Skip the special _parameters / _buffers
        # / _modules dicts — already handled above.
        for name, val in list(submod.__dict__.items()):
            if name in ("_parameters", "_buffers", "_modules"):
                continue
            if not isinstance(val, torch.Tensor):
                continue
            if val.device.type == "meta":
                continue
            submod.__dict__[name] = _replacement_for(val)


_META_PARAM_KEEPALIVE: list = []
"""Holds references to the original neuron parameters/buffers we replaced
during the in-child meta swap. The Python destructor for a neuron
tensor calls ``nrt_tensor_free``, which fails in NRT_STATE_CHILD. By
keeping a strong reference, we defer the free until child exit (where
the OS reaps process memory directly without going through NRT)."""


def _underlying_module(model: Any) -> Any:
    """Return the underlying nn.Module of a torch.compile-wrapped model.

    OptimizedModule keeps a reference to the original module under
    ``_orig_mod``. Mutations on that propagate to all sibling
    OptimizedModule wrappers that share the same underlying module.
    """
    if model is None:
        return None
    return getattr(model, "_orig_mod", model)
