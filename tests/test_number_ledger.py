from scripts import number_ledger as nl


def _src(text):
    out = []
    for tok, *_ in nl.numbers(text, skip_headings=False):
        v, d, p = nl.parse(tok)
        out.append((v, d, p, tok.replace(",", "").lstrip("+"), "s.txt", 1))
    return out


def test_parse_and_numbers():
    assert nl.parse("3,165") == (3165.0, 0, False)
    assert nl.parse("+0.316") == (0.316, 3, False)
    assert nl.parse("16.8%") == (16.8, 1, True)
    toks = [t for t, *_ in nl.numbers("## 4.1 heading\nM5 has 3,165 triplets, P = 0.56 and 2e-11.")]
    assert toks == ["3,165", "0.56", "2e-11"]  # heading skipped; M5 is a name, not a number


def test_match():
    src = _src("triplets 3165; P(map later) = 0.560; share 0.168; std. difference +0.316; median 0.3312")
    assert nl.match("3,165", src)[0] == "exact"
    assert nl.match("0.56", src)[0] == "rounded"
    assert nl.match("16.8%", src)[0] == "rounded"
    assert nl.match("+0.32", src)[0] == "rounded"
    assert nl.match("0.331", src)[0] == "rounded"
    assert nl.match("0.42", src)[0] == "NO SOURCE"
    src = _src("mean +2.661e+05; median +7677; bias -115")
    assert nl.match("+266", src, " kW")[0] == "rounded" and nl.match("7.7", src, " kW")[0] == "rounded"
    assert nl.match("115", src)[0] == "exact, other sign"


def test_direction_words():
    rows = nl.ledger("the lead was found 115 ms late, L above K1 by +923 A", _src("bias -115; +923"))
    d = {r["number"]: r for r in rows}
    assert d["115"]["status"] == "exact, other sign" and "late" in d["115"]["direction"]
    assert "above" in d["+923"]["direction"]


def test_e_notation_rounded():
    src = [(6.464e-06, 0, False, "6.464e-06", "s.txt", 1), (-3.364e-07, 0, False, "-3.364e-07", "s.txt", 2)]
    assert nl.match("+6.46e-6", src)[0] == "rounded"
    assert nl.match("-3.4e-7", src)[0] == "rounded"
    assert nl.match("+6.5e-6", src)[0] == "rounded"
    assert nl.match("+6.47e-6", src)[0] == "NO SOURCE"
