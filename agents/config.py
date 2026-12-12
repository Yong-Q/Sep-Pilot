"""Agent configuration and API settings."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CODEX_MODEL = "gpt-6.2-sol"
LEGACY_ROOT = Path("/home/user/gcmc_agent/BiMemAgent")
ENV_DIR = PROJECT_ROOT / "env"


@dataclass
class AgentConfig:
    """Central configuration for the agent system."""

    # API settings
    api_key: str = ""
    base_url: str = ""
    model: str = "mimo-v2.5-pro"  # Use mimo-v2.5-pro as default
    model_provider: str = "anthropic"  # anthropic API or locally logged-in codex_cli
    coordinator_reasoning_effort: str = 'low'  # Routing only; specialists retain provider defaults.
    max_tokens: int = 16384  # Increase for longer responses
    temperature: float = 0.7  # Add temperature for more creative responses

    # Orchestrator settings
    orchestrator_model: str = ""
    specialist_model: str = ""
    # A user-supplied connection is a complete endpoint/model choice.  It must
    # override Agent definition defaults instead of only filling blank models.
    force_model_override: bool = False
    max_orchestrator_turns: int = 50
    max_specialist_turns: int = 20

    # Paths
    project_root: Path = PROJECT_ROOT
    legacy_root: Path = LEGACY_ROOT

    # Tool execution
    execute_by_default: bool = False

    # Interaction settings
    ask_for_missing_params: bool = True  # Ask user for missing parameters
    require_all_agents: bool = True  # Require all agents to participate
    require_literature_alignment: bool = True  # Require literature alignment

    # Tool paths (loaded from env/tools.json)
    _tools_config: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.model_provider == "codex_cli":
            self.model = os.environ.get("BIMEM_CODEX_MODEL") or DEFAULT_CODEX_MODEL
            self.force_model_override = True
        if not self.orchestrator_model:
            self.orchestrator_model = self.model
        if not self.specialist_model:
            self.specialist_model = self.model
        # Load tools config
        self._load_tools_config()

    def _load_tools_config(self):
        """Load tool paths from env/tools.json"""
        tools_path = self.project_root / "env" / "tools.json"
        if tools_path.exists():
            with open(tools_path, "r") as f:
                self._tools_config = json.load(f)

    @property
    def zeopp_path(self) -> str:
        return self._tools_config.get("zeopp", {}).get("path", "/home/user/zeo++-0.3/network")

    @property
    def raspa_path(self) -> str:
        return self._tools_config.get("raspa", {}).get("path", "/home/user/RASPA2/simulations")

    @property
    def pormake_path(self) -> str:
        return self._tools_config.get("pormake", {}).get("path", "/opt/pormake")

    @property
    def pormake_python(self) -> str:
        configured = self._tools_config.get("pormake", {}).get("python")
        return configured or str(Path(self.pormake_path) / "bin" / "python")

    @property
    def conda_path(self) -> str:
        return self._tools_config.get("conda", {}).get("path", "/opt/conda/miniconda/3-python3.9.13/etc/profile.d/conda.sh")

    @property
    def string_tst_config(self) -> Dict[str, str]:
        """Reuse the existing String installation entries in runtime.json."""
        from bimem_agent import paths
        paths.load_runtime_config.cache_clear()
        software = paths.get_runtime_section('software')
        runtime = {'python': str(paths.get_config_path('paths', 'agent_env_python'))}
        for field, key in (('executable', 'string_tst_executable'),
                           ('generator', 'string_tst_generate_script')):
            if key in software:
                runtime[field] = str(paths.get_config_path('software', key))
        return runtime

    @property
    def lammps_config(self) -> Dict[str, str]:
        """Read MD installation paths from the existing canonical runtime config."""
        from bimem_agent import paths
        # A live session must see the next saved deployment configuration,
        # including the canonical BIMEM_RUNTIME_CONFIG override.
        paths.load_runtime_config.cache_clear()
        software = paths.get_runtime_section('software')
        runtime = {'python': str(paths.get_config_path('paths', 'agent_env_python'))}
        for field, key in (('executable', 'lammps_executable'),
                           ('mpi_executable', 'mpi_executable'),
                           ('interface_executable', 'lammps_interface_executable')):
            if key in software:
                runtime[field] = str(paths.get_config_path('software', key))
        if 'lammps_library_path' in software:
            value = software['lammps_library_path']
            if not isinstance(value, str):
                raise ValueError('software.lammps_library_path must be a string')
            runtime['library_path'] = value
        return runtime

    @classmethod
    def from_env_dir(cls, env_dir: Path | str | None = None, **overrides: Any) -> AgentConfig:
        """Load config from env/settings.json (third-party proxy format)."""
        env_dir = Path(env_dir) if env_dir else ENV_DIR
        settings_path = env_dir / "settings.json"

        if not settings_path.exists():
            raise FileNotFoundError(f"No settings.json found at {settings_path}")

        with open(settings_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        env = raw.get("env", {})
        values = dict(
            api_key=env.get("ANTHROPIC_AUTH_TOKEN", os.environ.get("ANTHROPIC_API_KEY", "")),
            base_url=env.get("ANTHROPIC_BASE_URL", ""),
            model=env.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
            model_provider=os.environ.get("BIMEM_MODEL_PROVIDER", raw.get("model_provider", "anthropic")),
        )
        values.update({key: value for key, value in overrides.items() if key in cls.__dataclass_fields__})
        return cls(**values)

    @classmethod
    def from_env(cls, **overrides: Any) -> AgentConfig:
        """Create config from environment variables with overrides."""
        # Try env dir first
        if ENV_DIR.exists() and (ENV_DIR / "settings.json").exists():
            return cls.from_env_dir(**overrides)

        values = dict(
            api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
            base_url=os.environ.get("ANTHROPIC_BASE_URL", ""),
            model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
            model_provider=os.environ.get("BIMEM_MODEL_PROVIDER", "anthropic"),
        )
        values.update({key: value for key, value in overrides.items() if key in cls.__dataclass_fields__})
        return cls(**values)


_config: Optional[AgentConfig] = None


def get_config() -> AgentConfig:
    """Get or create the global config singleton."""
    global _config
    if _config is None:
        _config = AgentConfig.from_env()
    return _config


def set_config(config: AgentConfig) -> None:
    """Set the global config singleton."""
    global _config
    _config = config
