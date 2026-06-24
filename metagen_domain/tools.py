"""Metamaterial copilot tools (pure).

Each handler is `(args, ToolEnv) -> ToolOutcome`: resolve code (from args or the
injected `state`), run the requested work via the kernel runner, and return a
model-facing result plus an artifact that *reports what was produced*. No
caching, no viewer routing, no candidate/editor branching — the host reacts to
the artifact stream (the studio caches + routes; a benchmark ignores it). The
artifact's mesh fields are present only if a mesh was produced (keeps the
sim-only / skip-marching-cubes path open). See ../../docs/phase2b_domain_extraction.md.
"""
from __future__ import annotations

import time

from dsl_copilot_core import Tool, ToolOutcome
from dsl_copilot_core.types import Artifact, ToolDef

from .compile import hash_code
from .kernel_runner import run_geometry_result, run_sim_result

_K = {'current': 1, 'global': 8, 'experimental': 8}   # legacy mode -> multistart K


TOOLS = [
    {
        "name": "propose_edit",
        "description": (
            "Propose a complete replacement of the current code. The edit is "
            "shown to the user as a diff; they accept or reject it. You will not "
            "see their decision within this turn — if they accept, the next user "
            "message will reflect the new code. Always use this tool to make code "
            "changes; do not include code blocks in chat text. Pass the **full** "
            "new file."),
        "input_schema": {"type": "object", "required": ["new_code", "summary"],
            "properties": {
                "new_code": {"type": "string", "description": "The complete new contents of the user's code.py."},
                "summary": {"type": "string", "description": "One-sentence summary of the change."}}},
    },
    {
        "name": "run_geometry",
        "description": (
            "Generate the voxelized geometry at the given resolution and TPMS "
            "optimizer mode. Returns volume fraction, fill fraction, and mesh "
            "vertex/triangle counts. By default runs the user's current editor "
            "code (and updates their 3D viewer). Pass `code` to instead test a "
            "candidate program privately, in the background, without touching the "
            "editor or viewer — use this to try an idea before proposing it."),
        "input_schema": {"type": "object", "required": ["resolution"],
            "properties": {
                "resolution": {"type": "integer", "minimum": 8, "maximum": 256,
                    "description": "Voxelization resolution. Multigrid-valid (GPU) values: 17, 33, 49, 65, 97, 129."},
                "tpms_optimizer_mode": {"type": "string", "enum": ["current", "global", "experimental"],
                    "description": "TPMS surface solver. 'current' is fast (BOBYQA only); 'global' adds an ESCH pre-search (~10x). Default: current."},
                "code": {"type": "string",
                    "description": "Optional candidate make_structure() program to run INSTEAD of the editor code, privately. Omit to run the editor code."}}},
    },
    {
        "name": "run_simulation",
        "description": (
            "Run periodic-homogenization on the geometry. Returns the 6x6 "
            "stiffness matrix C plus derived properties (E, K, G, ν, anisotropy). "
            "Auto-runs geometry first. By default uses the editor code; pass "
            "`code` to test a candidate privately without touching the editor/viewer."),
        "input_schema": {"type": "object", "required": ["resolution"],
            "properties": {
                "resolution": {"type": "integer", "minimum": 8, "maximum": 256},
                "backend": {"type": "string", "enum": ["auto", "gpu", "cpu"],
                    "description": "Solver backend. 'auto' uses GPU when valid, else CPU. Default: auto."},
                "tpms_optimizer_mode": {"type": "string", "enum": ["current", "global", "experimental"]},
                "code": {"type": "string", "description": "Optional candidate program to simulate instead of the editor code, privately."},
                "E": {"type": "number", "description": "Young's modulus of solid material. Default 1.0."},
                "nu": {"type": "number", "description": "Poisson's ratio. Default 0.45."}}},
    },
]


def _resolve_code(args, env):
    state = env.get('state')
    editor_code = getattr(state, 'code', '') if state is not None else ''
    code = args.get('code') or editor_code
    candidate = bool(args.get('code')) and code != editor_code
    return code, candidate


async def _propose_edit(args, env) -> ToolOutcome:
    return ToolOutcome(
        result={'ok': True, 'note': 'Edit proposed. The user will accept or reject; '
                                    'you will see their decision in the next turn.'},
        artifacts=[Artifact(kind='proposal', data={
            'kind': 'proposal', 'new_code': args.get('new_code', ''),
            'summary': args.get('summary', '')})])


async def _run_geometry(args, env) -> ToolOutcome:
    resolution = int(args.get('resolution', 33))
    mode = args.get('tpms_optimizer_mode', 'current')
    code, candidate = _resolve_code(args, env)
    ran = 'candidate' if candidate else 'editor'
    code_hash = hash_code(code)
    t0 = time.perf_counter()
    try:
        g = await run_geometry_result(code, resolution, _K.get(mode, 1))
    except Exception as e:  # noqa: BLE001 — surfaces compile + kernel failures
        return ToolOutcome(result={'ok': False, 'error': str(e), 'ran': ran}, error=True)
    elapsed = round(time.perf_counter() - t0, 3)
    summary = {
        'code_hash': code_hash, 'resolution': resolution,
        'cell_resolution': g['cell_resolution'], 'tpms_optimizer_mode': mode,
        'volume_fraction': g['volume_fraction'],
        'fill_fraction': (g['n_active_voxels'] / g['n_total_voxels']
                          if g['n_total_voxels'] else 0.0),
        'n_active_voxels': g['n_active_voxels'], 'n_total_voxels': g['n_total_voxels'],
        'elapsed_s': elapsed, 'ran': ran,
    }
    data = {'kind': 'geometry_done', 'candidate': candidate, **summary,
            'n_vertices': g['n_vertices'], 'n_triangles': g['n_triangles']}
    if 'vertices_b64' in g:        # present only if a mesh was produced
        data['vertices_b64'] = g['vertices_b64']
        data['triangles_b64'] = g['triangles_b64']
    return ToolOutcome(result={'ok': True, **summary},
                       artifacts=[Artifact(kind='geometry_done', data=data)])


async def _run_simulation(args, env) -> ToolOutcome:
    resolution = int(args.get('resolution', 33))
    backend = args.get('backend', 'auto')
    mode = args.get('tpms_optimizer_mode', 'current')
    E = float(args.get('E', 1.0)); nu = float(args.get('nu', 0.45))
    code, candidate = _resolve_code(args, env)
    ran = 'candidate' if candidate else 'editor'
    code_hash = hash_code(code)
    t0 = time.perf_counter()
    try:
        s = await run_sim_result(code, resolution, _K.get(mode, 1), backend, E, nu)
    except Exception as e:  # noqa: BLE001
        return ToolOutcome(result={'ok': False, 'error': str(e), 'ran': ran}, error=True)
    elapsed = round(time.perf_counter() - t0, 3)
    summary = {
        'code_hash': code_hash, 'resolution': resolution, 'tpms_optimizer_mode': mode,
        'backend_used': s['solver_used'], 'C_matrix': s['C_matrix'],
        'properties': s['properties'], 'elapsed_s': elapsed, 'ran': ran,
    }
    return ToolOutcome(result={'ok': True, **summary},
                       artifacts=[Artifact(kind='sim_done',
                                           data={'kind': 'sim_done', 'candidate': candidate, **summary})])


_DISPATCH = {'propose_edit': _propose_edit, 'run_geometry': _run_geometry,
             'run_simulation': _run_simulation}


def build_tools() -> list[Tool]:
    return [Tool(defn=ToolDef(name=t['name'], description=t['description'],
                              schema=t['input_schema']),
                 handler=_DISPATCH[t['name']])
            for t in TOOLS if t['name'] in _DISPATCH]
