import iondiff


def test_version_exists():
    assert isinstance(iondiff.__version__, str)
    