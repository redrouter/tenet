"""EasySteer DiffMean: additive steering along the per-layer class-mean difference.

Source: EasySteer (Apache-2.0), arXiv:2509.25175, written description of its
``diffmean`` extractor at ``token_pos=-1`` and ``direct`` addition ``h + scale * v``.
Each chosen layer gets its own unit mean-difference vector; the dose is stored in
units of that layer's median residual norm. ``--positions response_mean`` reads the
mean over the model's own first response tokens instead (Chen et al., "Persona
Vectors", arXiv:2507.21509).
"""

from tenet.extract.directions import difference_in_means
from tenet.extract.pipeline import Built, Method, layer_at, push
from tenet.extract.search import Parameter

SOURCE = "EasySteer DiffMean, arXiv:2509.25175"


def build(acts, req):
    layers = list(req.layers or [layer_at(req.params["layer"], acts.n_layers)])
    vectors = difference_in_means(acts.statistics()).vectors[layers, 0]
    op, details = push("diffmean", vectors, layers, acts, req.intent)
    return Built([op], layers, details)


METHOD = Method("easysteer_diffmean", "add", SOURCE, {"layer": Parameter("float", 0.2, 0.8)},
                {"layer": 0.5}, build, positions=("last", "response_mean"))
COMPONENT = METHOD.component
