import pytest

from avlingua.registry import Registry


def test_register_and_get():
    reg: Registry = Registry("thing")

    @reg.register("foo")
    class Foo:
        pass

    assert reg.get("foo") is Foo
    assert "foo" in reg
    assert reg.available() == ["foo"]


def test_duplicate_registration_raises():
    reg: Registry = Registry("thing")

    @reg.register("dup")
    class A:
        pass

    with pytest.raises(KeyError):

        @reg.register("dup")
        class B:
            pass


def test_unknown_lookup_raises():
    reg: Registry = Registry("thing")
    with pytest.raises(KeyError):
        reg.get("missing")


def test_global_registries_exist():
    from avlingua.registry import encoder_registry, llm_registry, projector_registry

    for reg in (encoder_registry, projector_registry, llm_registry):
        assert isinstance(reg, Registry)
