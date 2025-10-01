import pytest

from avlingua.tokenizer import AUDIO_TOKEN, VIDEO_TOKEN, SimpleTokenizer


@pytest.fixture
def tok():
    return SimpleTokenizer(vocab_size=1000)


def test_special_tokens_have_stable_ids(tok):
    assert tok.token_to_id("<pad>") == 0
    assert tok.token_to_id(AUDIO_TOKEN) == tok.special[AUDIO_TOKEN]
    assert tok.token_to_id(VIDEO_TOKEN) == tok.special[VIDEO_TOKEN]


def test_encode_adds_bos_eos(tok):
    ids = tok.encode("hello world")
    assert ids[0] == tok.special["<bos>"]
    assert ids[-1] == tok.special["<eos>"]


def test_encode_without_special(tok):
    ids = tok.encode("hello", add_special=False)
    assert tok.special["<bos>"] not in ids


def test_hashing_is_deterministic(tok):
    assert tok.token_to_id("multimodal") == tok.token_to_id("multimodal")


def test_ids_within_vocab(tok):
    for word in ["音频", "video", "questionmark", "42"]:
        assert 0 <= tok.token_to_id(word) < tok.vocab_size


def test_tokenize_splits_markers(tok):
    toks = tok.tokenize(f"看{VIDEO_TOKEN}这里")
    assert VIDEO_TOKEN in toks


def test_reject_tiny_vocab():
    with pytest.raises(ValueError):
        SimpleTokenizer(vocab_size=3)
