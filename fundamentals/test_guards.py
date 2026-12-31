"""Bank/insurer/REIT guard and the peer outlier screen."""
import pytest

from fundamentals import dcf, peers, sector
from fundamentals.agents.valuation_agent import compute_numbers
from fundamentals.agents._common import ToolRun
from fundamentals.test_fundamentals import fixed_now, mock_yf, peer_env  # noqa: F401  (fixtures)


@pytest.mark.parametrize("industry,kind", [
    ("Banks - Diversified", "bank"), ("Banks—Regional", "bank"), ("Insurance - Life", "insurer"),
    ("REIT - Retail", "reit"), ("Insurance Brokers", None), ("Credit Services", None), ("Semiconductors", None), (None, None),
])
def test_classify(industry, kind):
    assert sector.classify(industry) == kind


def test_bank_gets_no_dcf_and_only_pe_pb(peer_env, monkeypatch):
    for module in (dcf, peers):
        monkeypatch.setattr(module, "company_type", lambda t: ("bank", "Banks - Diversified"))
    with pytest.raises(dcf.ValuationError, match="financial_company"):
        dcf.run_dcf("AAPL")
    r = peers.compute_peer_valuation("AAPL", ["P1", "P2", "P3"])
    assert [s.multiple for s in r.stats] == ["pe", "price_to_book"] and r.company_type == "bank"
    assert all(s.implied_price_mid is not None for s in r.stats)
    assert [s.information_only for s in r.stats] == [False, True]
    assert r.implied_price_median_of_medians == r.stats[0].implied_price_mid
    n = compute_numbers([ToolRun(name="compute_peer_valuation", input={}, output={"ok": True, "data": r.model_dump(mode="json")})])
    assert n.peers_mid == r.stats[0].implied_price_mid and n.peer_multiple_spread is None


def _rows(**values):
    return [peers.PeerRow(ticker=t, basis_used="ttm", pe=v) for t, v in values.items()]


def test_screen_drops_capped_and_far_values():
    kept, excluded = peers._screen("pe", _rows(A=20.0, B=25.0, C=30.0, D=90.0, E=180.0))
    assert kept == [20.0, 25.0, 30.0] and set(excluded) == {"D", "E"}


def test_screen_leaves_a_normal_set_alone():
    kept, excluded = peers._screen("pe", _rows(A=12.0, B=25.0, C=40.0))
    assert len(kept) == 3 and not excluded


def test_spread_between_multiples():
    data = {"price": 100.0, "stats": [{"implied_price_mid": 150.0}, {"implied_price_mid": 400.0}]}
    n = compute_numbers([ToolRun(name="compute_peer_valuation", input={}, output={"ok": True, "data": data})])
    assert n.peer_multiple_spread == pytest.approx(2.67)
