import numpy as np
import pandas as pd
import pytest

from synertox import artifacts
from synertox.data import audit_summary
from synertox.evaluate import project_minutes, time_fits
from synertox.hoddi import build_id_map, find_hoddi_paths, smiles_by_drug_id
from synertox.plots import plot_summary
from synertox.splits import describe_splits


def test_audit_summary_flags_mismatch(syn):
    t = audit_summary(syn).set_index("quantity")          # default expectations are the real O'Neil
    assert t.loc["rows", "observed"] == len(syn.rows)
    assert not t.loc["rows", "match"] and not t.loc["drugs", "match"]
    ok = audit_summary(syn, {"rows": len(syn.rows)}).set_index("quantity")
    assert ok.loc["rows", "match"] == True            # noqa: E712 (numpy bool)
    assert ok.loc["drugs", "match"] is None and pd.isna(ok.loc["drugs", "audit"])


def test_describe_splits_runs_leak_checks_and_counts(syn):
    t = describe_splits(syn.rows, ["leave_pair_out", "leave_drug_out", "leave_cell_line_out"], 3)
    assert len(t) == 9 and (t.n_test > 0).all()
    d = t[t.split == "leave_drug_out"]
    assert d.held_out_drugs.notna().all()
    c = t[t.split == "leave_cell_line_out"]
    assert c.test_cell_lines.sum() == syn.rows.cell_line.nunique()   # each cell line tested once


def test_find_paths_and_id_map(tmp_path, syn):
    (tmp_path / "a" / "positive_samples").mkdir(parents=True)
    (tmp_path / "a" / "positive_samples" / "x.csv").write_text("a\n1\n")
    (tmp_path / "dict").mkdir()
    (tmp_path / "dict" / "DrugBankID2SMILES.csv").write_text("id,smiles\n")
    p = find_hoddi_paths(str(tmp_path))
    assert p["positive_dirs"] == [str(tmp_path / "a" / "positive_samples")]
    assert p["smiles_files"] == [str(tmp_path / "dict" / "DrugBankID2SMILES.csv")]
    tab = pd.DataFrame({"DrugBank ID": ["DB1", "DB2", "DB3"],
                        "SMILES": ["CC(=O)Oc1ccccc1C(=O)O", None, "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]"]})
    idm, canon = build_id_map(tab)
    assert idm == {"DB1": "BSYNRYMUTXBXSQ", "DB3": "BSYNRYMUTXBXSQ"}     # DB2 has no structure
    assert smiles_by_drug_id(canon)["BSYNRYMUTXBXSQ"] == "CC(=O)Oc1ccccc1C(=O)O"
    assert build_id_map(tab.rename(columns={"DrugBank ID": "k"}), "k", "SMILES")[0] == idm


def test_time_fits_and_projection(syn):
    times, bad = time_fits(syn, n_bits=64, n_splits=3)
    assert set(times) == {"pair_mean", "cell_line_mean", "gbm_ecfp_pca", "mlp_ecfp_pca"}
    assert bad == [] and all(v >= 0 for v in times.values())
    assert np.isclose(project_minutes({"a": 60.0}, 5, 4, 2), 40.0)


def test_plot_writes_file_with_serif_text(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    summ = pd.DataFrame({"split": ["s1", "s2"] * 2, "model": ["m1"] * 2 + ["m2"] * 2,
                         "pearson_mean": [.5, np.nan, .2, .1], "pearson_sd": [.1, np.nan, .1, .1]})
    out = tmp_path / "f.png"
    fig = plot_summary(summ, "pearson", path=str(out))
    assert out.stat().st_size > 1000
    from matplotlib import font_manager
    fam = font_manager.FontProperties(family=fig.axes[0].yaxis.label.get_fontfamily())
    assert fig.axes[0].yaxis.label.get_fontfamily() == ["serif"]


def test_artifact_roundtrip_and_missing(tmp_path, syn):
    artifacts.save(syn, tmp_path, "x.pkl")
    back = artifacts.load(tmp_path, "x.pkl")
    pd.testing.assert_frame_equal(back.rows, syn.rows)
    with pytest.raises(FileNotFoundError, match="previous stage"):
        artifacts.load(tmp_path, "nope.pkl")


def test_oneil_cache_downloads_once(tmp_path, monkeypatch):
    from synertox import data as D
    calls = []
    monkeypatch.setattr(D, "_tdc_download", lambda name: calls.append(name) or pd.DataFrame({"a": [1, 2]}))
    a = D.load_oneil_raw(tmp_path / "raw")
    b = D.load_oneil_raw(tmp_path / "raw")
    assert len(calls) == 1 and a.equals(b)
    D.load_oneil_raw(tmp_path / "raw", refresh=True)
    assert len(calls) == 2


def test_hoddi_cache_roundtrip_and_lfs_refusal(tmp_path):
    from synertox.hoddi import cache_hoddi, cached_hoddi
    src = tmp_path / "src"; src.mkdir()
    (src / "a.csv").write_text("report_id,source,target,SE_label\n1,A,B,x\n")
    smi = tmp_path / "s.csv"; smi.write_text("id,smiles\nDB1,CC\n")
    cache = str(tmp_path / "cache")
    assert cached_hoddi(cache) is None
    pos, sm = cache_hoddi(str(src), str(smi), cache)
    assert (tmp_path / "cache" / "hoddi" / "positive_samples" / "a.csv").exists()
    assert cached_hoddi(cache) == (pos, sm)
    (src / "b.csv").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0\n")
    with pytest.raises(RuntimeError, match="LFS"):
        cache_hoddi(str(src), str(smi), str(tmp_path / "cache2"))
    assert cached_hoddi(str(tmp_path / "cache2")) is None


def test_ensure_tdc_installs_what_is_missing_in_order():
    from synertox.data import ensure_tdc
    needed = ["tdc", "pkg_resources", "fuzzywuzzy"]
    state = {"have": set()}
    log = []

    def fake_import():
        for m in needed:
            if m not in state["have"]:
                raise ModuleNotFoundError(f"No module named '{m}'", name=m)

    def fake_pip(*a):
        log.append(a)
        pkg = {"PyTDC": "tdc", "setuptools<81": "pkg_resources", "fuzzywuzzy": "fuzzywuzzy"}[a[0]]
        state["have"].add(pkg)
        return True, ""

    assert ensure_tdc(_try_import=fake_import, _pip=fake_pip) == ["PyTDC", "setuptools<81", "fuzzywuzzy"]
    assert log[0] == ("PyTDC", "--no-deps")
    assert ensure_tdc(_try_import=fake_import, _pip=fake_pip) == []           # already importable


def test_ensure_tdc_reports_failed_install_and_gives_up():
    from synertox.data import ensure_tdc

    def always_missing():
        raise ModuleNotFoundError("No module named 'zzz'", name="zzz")

    with pytest.raises(RuntimeError, match="zzz"):
        ensure_tdc(_try_import=always_missing, _pip=lambda *a: (False, "boom"))
    with pytest.raises(RuntimeError, match="still not importable"):
        ensure_tdc(max_installs=2, _try_import=always_missing, _pip=lambda *a: (True, ""))


def test_html_download_is_detected_removed_and_explained(tmp_path, monkeypatch):
    import sys
    import types
    from synertox import data as D
    d = tmp_path / "data"; d.mkdir()
    (d / "oncopolypharmacology.pkl").write_bytes(b"<html><body>Rate limit exceeded</body></html>")
    (d / "ok.bin").write_bytes(b"\x80\x04binary")

    class FakeDrugSyn:
        def __init__(self, name):
            raise ValueError("invalid load key, '<'.")
    mod = types.ModuleType("tdc.multi_pred"); mod.DrugSyn = FakeDrugSyn
    monkeypatch.setitem(sys.modules, "tdc", types.ModuleType("tdc"))
    monkeypatch.setitem(sys.modules, "tdc.multi_pred", mod)
    with pytest.raises(RuntimeError, match="Rate limit exceeded") as ei:
        D._tdc_download("oncopolypharmacology", data_dir=str(d), report_every=0.01)
    assert "datafile/4167358" in str(ei.value) and "own browser" in str(ei.value)
    assert not (d / "oncopolypharmacology.pkl").exists() and (d / "ok.bin").exists()
    with pytest.raises(ValueError):                       # no HTML left: original error is raised
        D._tdc_download("oncopolypharmacology", data_dir=str(d), report_every=0.01)


def test_manual_file_is_picked_up_and_cached(tmp_path, monkeypatch):
    from synertox import data as D
    pd.DataFrame({"a": [1, 2, 3]}).to_pickle(tmp_path / "oncopolypharmacology.pkl")
    monkeypatch.setattr(D, "_tdc_download", lambda name: 1 / 0)       # must not be called
    raw = D.load_oneil_raw(tmp_path)
    assert len(raw) == 3 and (tmp_path / "oncopolypharmacology_raw.pkl").exists()
    assert len(D.load_oneil_raw(tmp_path)) == 3                       # second call: from the cache
