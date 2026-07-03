from avlingua.metrics import bleu, cider, exact_match, rouge_l, token_f1, tokenize


def test_tokenize_lowercases():
    assert tokenize("Hello WORLD") == ["hello", "world"]


def test_bleu_perfect_match():
    assert bleu("the cat sat", "the cat sat", max_n=2) == 1.0


def test_bleu_zero_on_disjoint():
    assert bleu("a b c", "x y z") == 0.0


def test_bleu_brevity_penalty():
    full = bleu("the cat", "the cat sat on the mat")
    assert 0.0 <= full < 1.0


def test_rouge_l_perfect():
    assert rouge_l("a b c d", "a b c d") == 1.0


def test_rouge_l_partial():
    score = rouge_l("the quick fox", "the slow fox")
    assert 0.0 < score < 1.0


def test_rouge_l_empty():
    assert rouge_l("", "abc") == 0.0


