from scripts.audit_pdf_reading_order import anchors, displacement


def test_swap_detected_even_with_exact_word_inventory():
    a, b, c = "một hai ba bốn năm", "sáu bảy tám chín mười", "doanh thu theo từng năm"
    expected = " ".join((a, b, c))
    assert anchors(expected, expected) == [(0, 0), (5, 5), (10, 10)]
    assert displacement(anchors(expected, " ".join((c, a, b)))) == 1
    assert displacement(anchors(expected, " ".join((c, b, a)))) == 2


def test_skip_duplicates_and_no_overlap():
    assert not anchors("1 2 1 2", "1 2", 2)
    assert not anchors("1 2", "1 2 1 2", 2)
    assert not anchors("1 2", "1 2")
    assert anchors("1 2 2 3", "1 2 3", 2) == [(0, 0)]
    assert displacement([]) == 0
