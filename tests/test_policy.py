from unittest.mock import Mock

import pytest

from sim.utils.launch_ad import check_alive, policy_io


def test_policy_failure_propagates():
    process = Mock()
    process.wait.return_value = 3
    process.poll.return_value = 3
    with pytest.raises(RuntimeError, match="output.txt"):
        with policy_io(process):
            pytest.fail("A dead policy cannot open a pipe.")
    with pytest.raises(RuntimeError, match="code 3"):
        check_alive(process)


def test_policy_bad_timeout(monkeypatch):
    monkeypatch.setenv("LATTE_POLICY_TIMEOUT", "0")
    process = Mock()
    process.poll.return_value = None
    with pytest.raises(ValueError):
        with policy_io(process):
            pytest.fail("Invalid timeout was accepted.")
