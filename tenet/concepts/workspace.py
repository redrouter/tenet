"""Resolve CLI concept and output names using the concept workspace defaults."""

from pathlib import Path

# Deliberate shared model-free helper dependency; moving Workspace and re-exporting
# it from the app requires changing the app helper outside this module.
from tenet.app.workspace import Workspace
from tenet.concepts import list_concepts


def extraction_paths(concept, output, root=None):
    """Explicit paths stay relative to cwd; bare names use workspace folders.

    Bundled concepts retain priority, as in `tenet concept show`. Workspace
    validation (including draft rejection) runs before a model is loaded.
    """
    workspace = Workspace(root)
    if Path(concept).name == concept and not concept.endswith('.json'):
        workspace.concept(concept)
        if concept not in list_concepts():
            concept = str(workspace.path('concepts', concept + '.json'))
    return concept, output_path(output, root)


def output_path(output, root=None):
    """A bare output filename belongs in workspace/files; never follow its symlinks."""
    if Path(output).name != output:
        return output
    workspace = Workspace(root)
    target = workspace.path('files', output)
    workspace.directory('files').mkdir(parents=True, exist_ok=True)
    return str(target)


def workspace_arguments(root, *, concept=None, output):
    """Pin workspace resolution in reproducible commands, including environment defaults."""
    bare_concept = concept is not None and Path(concept).name == concept and not concept.endswith('.json')
    if root is not None or bare_concept or Path(output).name == output:
        return ["--workspace", str(Workspace(root).root)]
    return []
