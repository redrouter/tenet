"""Difference in means, single direction, directional ablation (Arditi et al. 2024).

Source: Arditi et al., "Refusal in Language Models Is Mediated by a Single Direction",
arXiv:2406.11717. One unit direction, the positive-minus-negative mean at the
last post-instruction token of one layer, is removed from attention and MLP
writers of all blocks (default) or the chosen blocks. Embeddings are also
ablated when every block is selected.
"""

from tenet.extract.directions import difference_in_means
from tenet.extract.pipeline import Built, Method, ablation, layer_at
from tenet.extract.search import Parameter

SOURCE = "Arditi et al. 2024, arXiv:2406.11717"


def build(acts, req):
    source_layer = layer_at(req.params["direction_layer"], acts.n_layers)
    direction = difference_in_means(acts.statistics()).vectors[source_layer, 0]
    layers = list(req.layers or range(acts.n_layers))
    basis = direction.expand(len(layers), 1, -1).contiguous()
    return Built(ablation("ablate", basis, layers, acts.n_layers), layers,
                 {"direction_layer": source_layer, "scope": "global",
                  "application": "attention and MLP writers of chosen blocks",
                  "embeddings": layers == list(range(acts.n_layers))})


METHOD = Method("diff_means", "ablate", SOURCE, {"direction_layer": Parameter("float", 0.3, 0.9)},
                {"direction_layer": 0.6}, build, intents=("suppress",))
COMPONENT = METHOD.component
