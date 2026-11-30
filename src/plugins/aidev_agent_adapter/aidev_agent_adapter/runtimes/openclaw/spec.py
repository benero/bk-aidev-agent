"""OpenClaw 配置布局与快照渲染规范。"""

import json
from pathlib import Path
from typing import Any

from ..base import RuntimeSpec, validate_mcp_server
from ...enums import EngineType
from ...exceptions import PlatformError
from ...packages.storage import write_private
from ...protocols.models import Bundle, Settings


class OpenClawSpec(RuntimeSpec):
    engine = EngineType.OPENCLAW

    def managed_files(self) -> list[str]:
        return ["openclaw.json", "workspace/SOUL.md", "workspace/skills"]

    def prompt_path(self, stage: Path) -> Path:
        return stage / "workspace" / "SOUL.md"

    def skills_dir(self, stage: Path) -> Path:
        return stage / "workspace" / "skills"

    def snapshot_environment(self, path: Path, engine_config: Path | None = None) -> dict[str, str]:
        return {"OPENCLAW_CONFIG_PATH": str(engine_config or path / "openclaw.json")}

    def render_mcp(self, servers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for name, server in servers.items():
            url, transport, headers, selected = validate_mcp_server(name, server)
            # Native config belongs to a dedicated engine profile, not the user's global config.
            entry: dict[str, Any] = {
                "url": url,
                "headers": headers,
                "transport": "streamable-http" if transport == "http" else transport,
            }
            if selected is not None:
                if not selected:
                    entry["enabled"] = False
                else:
                    entry["toolFilter"] = {"include": selected}
            result[name] = entry
        return result

    def render_config(
        self,
        stage: Path,
        final: Path,
        settings: Settings,
        bundle: Bundle,
        mcp_servers: dict[str, dict[str, Any]],
        shared: Path | None,
    ) -> None:
        config = json.loads(json.dumps(settings.native_config))
        agents_cfg = config.get("agents") if isinstance(config.get("agents"), dict) else {}
        config["agents"] = agents_cfg
        defaults = agents_cfg.get("defaults") if isinstance(agents_cfg.get("defaults"), dict) else {}
        agents_cfg["defaults"] = defaults
        defaults["workspace"] = str(shared) if shared is not None else str(final / "workspace")
        defaults["skipBootstrap"] = True
        if bundle.model_code:
            name = settings.openclaw_model_provider
            models_cfg = config.get("models") if isinstance(config.get("models"), dict) else {}
            providers_cfg = models_cfg.get("providers") if isinstance(models_cfg.get("providers"), dict) else {}
            provider = providers_cfg.get(name)
            if not isinstance(provider, dict) or not provider.get("baseUrl"):
                raise PlatformError("configure a trusted OpenClaw model provider first")
            provider.setdefault("headers", {})["X-Model-Name"] = bundle.model_code
            provider["models"] = [{"id": bundle.model_code, "name": bundle.model_code}]
            defaults["model"] = f"{name}/{bundle.model_code}"
        config.setdefault("mcp", {})["servers"] = mcp_servers
        write_private(stage / "openclaw.json", json.dumps(config, ensure_ascii=False, indent=2))
