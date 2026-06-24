"""metagen-domain — the metamaterials domain pack.

metaDSL compile + kernel runner + the copilot tools/scorers/prompt, assembled
into a Domain for the generic machinery (dsl-copilot-core / dsl-eval-core).
Depends on the metagen runtime; runs standalone (offline eval with real tools,
no studio). See ../../docs/repository_architecture.md and phase2b_domain_extraction.md.
"""
from .compile import CompiledProgram, ProgramCache, hash_code
from .domain import build_domain
from .kernel_runner import run_geometry_result, run_sim_result
from .prompt import dsl_api_docs, system_text
from .scorers import make_scorer
from .suite import STARTER, load_suite
from .tools import TOOLS, build_tools

__all__ = ["build_domain", "build_tools", "TOOLS", "make_scorer",
           "load_suite", "STARTER", "system_text", "dsl_api_docs",
           "CompiledProgram", "ProgramCache", "hash_code",
           "run_geometry_result", "run_sim_result"]
