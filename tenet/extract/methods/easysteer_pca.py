"""EasySteer PCA: additive steering along the first principal axis of paired differences.

Source: EasySteer (Apache-2.0), arXiv:2509.25175, written description of its PCA
extractor. ``diff`` takes PC1 of centered index-aligned positive-minus-negative rows;
``center`` takes PC1 of each pair centered on its own centroid. Axes are signed
toward the mean difference; the dose is the class-mean difference in units of the
layer's median residual norm.
"""

from tenet.extract.directions import centered_pca, paired_pca
from tenet.extract.pipeline import Built, Method, layer_at, push
from tenet.extract.search import Parameter

SOURCE = "EasySteer PCA, arXiv:2509.25175"


def build(acts, req):
    layers = list(req.layers or [layer_at(req.params["layer"], acts.n_layers)])
    estimator = paired_pca if req.params["variant"] == "diff" else centered_pca
    vectors = estimator(acts.statistics()).vectors[layers, 0]
    op, details = push("pca", vectors, layers, acts, req.intent)
    return Built([op], layers, {**details, "variant": req.params["variant"], "pairing": "index_aligned"})


METHOD = Method("easysteer_pca", "add", SOURCE,
                {"layer": Parameter("float", 0.2, 0.8), "variant": Parameter("categorical", choices=("diff", "center"))},
                {"layer": 0.5, "variant": "diff"}, build, needs_rows=True)
COMPONENT = METHOD.component
