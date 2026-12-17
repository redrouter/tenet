"""Read-only registries, using the same catalog as the CLI."""

from fastapi import APIRouter

router = APIRouter()


@router.get("/catalog")
def catalog():
    from tenet.cli.main import build_parser, command_catalog

    return command_catalog(build_parser())


@router.get("/methods")
def extraction_methods():
    from tenet.cli.commands.extract import _catalog
    from tenet.extract.pipeline import methods

    return {"methods": _catalog(methods())}


@router.get("/export-targets")
def export_targets():
    from tenet.export.base import targets

    return {"targets": [
        {"name": name, "cli_export": getattr(module, "CLI_EXPORT", True),
         "cli_import": getattr(module, "CLI_IMPORT", callable(getattr(module, "import_file", None)))}
        for name, module in sorted(targets().items())
    ]}


@router.get("/models")
def models():
    from tenet.engine.models import MODELS

    return {"models": [{"name": spec.name, "repo": spec.hf_repo, "revision": spec.revision,
                        "layers": spec.n_layers, "d_model": spec.d_model,
                        "thinking": spec.thinking, "vision": spec.vision}
                       for spec in MODELS.values()]}
