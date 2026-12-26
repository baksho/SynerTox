import pytest

pytest.importorskip("rdkit")
from synertox.synthetic import make_synergy  # noqa: E402


@pytest.fixture(scope="session")
def syn():
    return make_synergy(n_drugs=14, n_cells=12, n_tissues=3, n_genes=30, density=0.5, seed=1)
