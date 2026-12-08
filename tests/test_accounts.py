from datetime import timedelta

import pytest

from travel_agent import accounts as A
from travel_agent.accounts import AccountError, AccountService, InMemoryAccountRepository


@pytest.fixture
def svc():
    return AccountService(InMemoryAccountRepository())


def test_register_and_sign_in(svc):
    acct = svc.register("Pratanu", "1234", "Pratanu")
    assert acct.username == "pratanu"  # normalised
    again = svc.sign_in("  PRATANU ", "1234")
    assert again.user_id == acct.user_id


def test_same_name_cannot_take_over_existing_profile(svc):
    svc.register("asha", "1111")
    with pytest.raises(AccountError, match="taken"):
        svc.register("Asha", "2222")


def test_wrong_pin_and_unknown_user_give_same_error(svc):
    svc.register("asha", "1111")
    with pytest.raises(AccountError) as wrong:
        svc.sign_in("asha", "9999")
    with pytest.raises(AccountError) as unknown:
        svc.sign_in("nobody", "9999")
    assert str(wrong.value) == str(unknown.value)


def test_lockout_after_repeated_wrong_pins(svc, monkeypatch):
    svc.register("asha", "1111")
    for _ in range(A.MAX_FAILED):
        with pytest.raises(AccountError):
            svc.sign_in("asha", "0000")
    with pytest.raises(AccountError, match="Too many"):
        svc.sign_in("asha", "1111")  # even the right PIN is refused while locked
    later = A._now() + timedelta(minutes=A.LOCK_MINUTES + 1)
    monkeypatch.setattr(A, "_now", lambda: later)
    assert svc.sign_in("asha", "1111").username == "asha"


@pytest.mark.parametrize("username,pin", [("ab", "1234"), ("bad name", "1234"), ("ok_name", "12"), ("ok_name", "abcd")])
def test_validation(svc, username, pin):
    with pytest.raises(AccountError):
        svc.register(username, pin)


def test_pin_is_hashed_not_stored():
    h = A.hash_pin("1234")
    assert "1234" not in h and A.verify_pin("1234", h) and not A.verify_pin("4321", h)
    assert A.hash_pin("1234") != h  # random salt
