"""Run the metaDSL geometry/sim kernel in a subprocess.

Why a subprocess: `metagen_kernel.generate()` is a C++ call that holds the GIL
for the whole (potentially minutes-long) TPMS solve. Spawning it as a child
keeps the host event loop responsive, lets us read the kernel's stdout for live
progress, and lets us kill it.

Dual role (worker/parent split, mirrors the reprocessing orchestrator):
  --worker <result_path> : read {mode, code, resolution, multistart_k, ...} JSON
      from stdin, compile + run Structure.geometry()/.simulate(), write result to
      <result_path> (npz/json). Kernel stdout (progress) flows through; a
      STUDIO_RESULT_READY sentinel marks success, STUDIO_ERROR <b64> a failure.
  (imported)             : run_geometry_result / run_sim_result run a worker to
      completion and return the result; parse_progress + the proc helpers are
      reused by a host that wants to stream progress (e.g. the studio).

`produce_mesh` controls whether geometry returns the triangle mesh (marching
cubes output). Sim only needs the voxel grid, so a sim-only/fast run can omit it
— the contract is "report what was produced", mesh optional. (The kernel-level
MC skip is task #82; today we still compute it and just gate serialization.)
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import signal
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_WORKER_MODULE = "metagen_domain.kernel_runner"

# --------------------------------------------------------------------------- #
# progress parsing — turn raw kernel stdout lines into structured events
# --------------------------------------------------------------------------- #
_RE_ATTEMPT = re.compile(r'^E\s+(\d+):\s*(.*)$')


def parse_progress(line: str) -> dict | None:
    s = line.strip()
    if not s:
        return None
    m = _RE_ATTEMPT.match(s)
    if m:
        return {'phase': 'multistart', 'attempt': int(m.group(1)), 'detail': s}
    if 'BOBYQA' in s or 'local optimization' in s:
        return {'phase': 'local_opt', 'detail': s}
    if 'ESCH' in s or 'global optimization' in s or 'DIRECT' in s:
        return {'phase': 'global_opt', 'detail': s}
    if s.startswith('MinF') or 'MinF:' in s:
        return {'phase': 'solve', 'detail': s}
    if s.startswith('#vertices in remeshed') or s.startswith('Tgt len'):
        return {'phase': 'remesh', 'detail': s}
    return None


def set_pdeathsig():
    """preexec in the worker child: SIGTERM us if the parent dies, so a crash /
    reload can't orphan the kernel solve. Linux-only; best-effort."""
    try:
        import ctypes
        PR_SET_PDEATHSIG = 1
        ctypes.CDLL('libc.so.6', use_errno=True).prctl(
            PR_SET_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0)
    except Exception:  # noqa: BLE001
        pass


def kill_proc(proc) -> bool:
    """SIGTERM a worker; returns False if already gone."""
    try:
        proc.terminate()
    except ProcessLookupError:
        return False
    return True


def _worker_cmd(result_path: str) -> list[str]:
    return ['stdbuf', '-oL', '-eL', sys.executable, '-u',
            '-m', _WORKER_MODULE, '--worker', result_path]


def _cleanup(path: str):
    try:
        os.remove(path)
    except OSError:
        pass


@dataclass
class _MiniJob:
    proc: object
    started: float


async def _run_worker(payload: dict, result_path: str, *,
                      on_proc=None) -> None:
    """Spawn the worker, feed it `payload`, await completion. Raises RuntimeError
    on a compile/run failure or nonzero exit. `on_proc(proc)` (optional) lets a
    host register the process for cancellation."""
    proc = await asyncio.create_subprocess_exec(
        *_worker_cmd(result_path),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        preexec_fn=set_pdeathsig,
    )
    if on_proc:
        on_proc(proc)
    try:
        out, _ = await proc.communicate(json.dumps(payload).encode('utf-8'))
    finally:
        if proc.returncode is None:
            kill_proc(proc)
    text = out.decode('utf-8', 'replace')
    for ln in text.splitlines():
        if ln.startswith('STUDIO_ERROR '):
            raise RuntimeError(base64.b64decode(
                ln[len('STUDIO_ERROR '):]).decode('utf-8', 'replace'))
    if proc.returncode != 0:
        raise RuntimeError(f'kernel worker exited {proc.returncode}: {text[-400:]}')


async def run_geometry_result(code: str, resolution: int, multistart_k: int,
                              produce_mesh: bool = True) -> dict:
    fd, rp = tempfile.mkstemp(suffix='.npz', prefix='mg_geo_')
    os.close(fd)
    try:
        await _run_worker({'mode': 'geometry', 'code': code,
                           'resolution': resolution, 'multistart_k': multistart_k,
                           'produce_mesh': produce_mesh}, rp)
        d = np.load(rp)
        out = {
            'cell_resolution': int(d['cell_resolution']),
            'volume_fraction': float(d['volume_fraction']),
            'n_active_voxels': int(d['n_active']),
            'n_total_voxels': int(d['n_total']),
        }
        verts = np.ascontiguousarray(d['verts'], np.float32)
        tris = np.ascontiguousarray(d['tris'], np.uint32)
        if verts.ndim == 2 and verts.size and tris.size:
            out.update({
                'n_vertices': int(verts.shape[0]),
                'n_triangles': int(tris.shape[0]),
                'vertices_b64': base64.b64encode(verts.tobytes()).decode('ascii'),
                'triangles_b64': base64.b64encode(tris.tobytes()).decode('ascii'),
            })
        else:
            out.update({'n_vertices': 0, 'n_triangles': 0})
        return out
    finally:
        _cleanup(rp)


async def run_sim_result(code: str, resolution: int, multistart_k: int,
                         backend: str, E: float, nu: float) -> dict:
    fd, rp = tempfile.mkstemp(suffix='.json', prefix='mg_sim_')
    os.close(fd)
    try:
        await _run_worker({'mode': 'simulate', 'code': code,
                           'resolution': resolution, 'multistart_k': multistart_k,
                           'backend': backend, 'E': E, 'nu': nu}, rp)
        with open(rp) as f:
            return json.load(f)  # {C_matrix, properties, solver_used}
    finally:
        _cleanup(rp)


# --------------------------------------------------------------------------- #
# worker side: one geometry/sim run, result to npz/json
# --------------------------------------------------------------------------- #
def _worker_main(result_path: str) -> int:
    # dev-checkout sys.path injection: make the sibling metagen packages
    # importable when not pip-installed (workspace root = metagen-dev).
    try:
        import metagen_dsl  # noqa: F401
    except ImportError:
        ws = Path(__file__).resolve().parents[2]
        for sub in ('metagen-dsl', 'metagen-kernel/build',
                    'metagen-simulator/build'):
            p = str(ws / sub)
            if p not in sys.path:
                sys.path.insert(0, p)

    payload = json.loads(sys.stdin.read())
    mode = payload.get('mode', 'geometry')
    code = payload['code']
    resolution = int(payload['resolution'])
    multistart_k = int(payload['multistart_k'])
    produce_mesh = bool(payload.get('produce_mesh', True))

    def _emit_error(msg: str) -> None:
        sys.stdout.write('STUDIO_ERROR ' + base64.b64encode(
            msg.encode('utf-8')).decode('ascii') + '\n')
        sys.stdout.flush()

    from metagen_domain.compile import _compile, hash_code
    compiled = _compile(code, hash_code(code))
    if compiled.error:
        _emit_error(compiled.error)
        return 3

    import traceback
    try:
        if mode == 'simulate':
            backend = payload.get('backend', 'auto')
            E = float(payload.get('E', 1.0))
            nu = float(payload.get('nu', 0.45))
            compiled.structure.geometry(
                resolution=resolution, tpms_multistart_k=multistart_k)
            sim = compiled.structure.simulate(
                resolution=resolution, backend=backend, E=E, nu=nu)
            with open(result_path, 'w') as f:
                json.dump({
                    'C_matrix': np.asarray(sim.C_matrix, dtype=float).tolist(),
                    'properties': {k: float(v) for k, v in sim.properties.items()},
                    'solver_used': str(sim.solver_used),
                }, f)
        else:
            geo = compiled.structure.geometry(
                resolution=resolution, tpms_multistart_k=multistart_k)
            vox = np.asarray(geo.voxel_active_cells)
            if produce_mesh:
                tv = np.asarray(geo.thickened_vertices)
                tt = np.asarray(geo.thickened_triangles)
                if not (tv.size and tt.size):
                    tv = np.asarray(geo.voxel_surface_vertices)
                    tt = np.asarray(geo.voxel_surface_triangles)
            else:
                # contract: caller didn't ask for a mesh (e.g. sim-only) → omit.
                # (#82 will skip the marching-cubes work in the kernel itself.)
                tv = np.empty((0, 3), np.float32)
                tt = np.empty((0, 3), np.uint32)
            np.savez(result_path,
                     verts=np.ascontiguousarray(tv, np.float32),
                     tris=np.ascontiguousarray(tt, np.uint32),
                     cell_resolution=int(geo.cell_resolution),
                     volume_fraction=float(geo.volume_fraction),
                     n_active=int(vox.sum()),
                     n_total=int(vox.size))
    except Exception:  # noqa: BLE001
        _emit_error(traceback.format_exc())
        return 4

    sys.stdout.write('STUDIO_RESULT_READY\n')
    sys.stdout.flush()
    return 0


if __name__ == '__main__':
    if len(sys.argv) >= 3 and sys.argv[1] == '--worker':
        sys.exit(_worker_main(sys.argv[2]))
    sys.stderr.write('usage: python -m metagen_domain.kernel_runner --worker <result_path>\n')
    sys.exit(2)
