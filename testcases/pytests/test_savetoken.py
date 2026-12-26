# Copyright 2004-2026 Tom Rothamel <pytom@bishoujo.us>
#
# Permission is hereby granted, free of charge, to any person
# obtaining a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
# LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
# WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

"""
Tests for renpy/savetoken.py: key caching and token loading, and how persistent data is checked while a game's first
session on a device is still allowed to merge unsigned, pre-token data.
"""

import os

import pytest

import renpy
from renpy import ecsign, savetoken

DATA = b"persistent data"


@pytest.fixture(autouse=True)
def isolate_tokens(monkeypatch):
    monkeypatch.setattr(savetoken, "signing_keys", [])
    monkeypatch.setattr(savetoken, "verifying_keys", [])
    monkeypatch.setattr(savetoken, "_loaded_signers", {})


def test_save_signatures_follow_loaded_tokens(tmp_path):
    first = ecsign.SigningKey.generate()
    second = ecsign.SigningKey.generate()
    tokens = tmp_path / "tokens"
    payload = b"checkpoint"

    tokens.write_text(savetoken.encode_line("signing-key", first.to_der()))
    savetoken.load_tokens(tokens)
    old = savetoken.sign_data(payload)
    assert savetoken.verify_data(payload, old)
    assert not savetoken.verify_data(payload + b"x", old)

    tokens.write_text(savetoken.encode_line("signing-key", second.to_der()))
    savetoken.load_tokens(tokens)
    new = savetoken.sign_data(payload)
    assert savetoken.verify_data(payload, new)
    assert not savetoken.verify_data(payload, old)
    assert savetoken.get_keys_from_signatures(new) == [second.verifying_key.to_der()]

    tokens.write_text(savetoken.encode_line("verifying-key", first.verifying_key.to_der()))
    savetoken.load_tokens(tokens)
    assert not savetoken.sign_data(payload)
    assert savetoken.verify_data(payload, old)
    assert not savetoken.verify_data(payload, new)


def test_direct_signing_keys_preserve_order(tmp_path):
    first = ecsign.SigningKey.generate()
    second = ecsign.SigningKey.generate()
    tokens = tmp_path / "tokens"
    tokens.write_text(savetoken.encode_line("signing-key", first.to_der()))
    savetoken.load_tokens(tokens)
    savetoken.signing_keys.insert(0, second.to_der())
    signatures = savetoken.sign_data(b"slot")
    assert savetoken.get_keys_from_signatures(signatures) == [
        second.verifying_key.to_der(),
        first.verifying_key.to_der(),
    ]
    for line in signatures.splitlines():
        assert savetoken.verify_data(b"slot", line, check_verifying=False)


@pytest.fixture
def tokens(tmp_path, mocker):
    """
    Generates a real signing key in a temporary token directory and loads it, with the upgrade exemption active, as
    on the first launch of a game. The module globals are patched so they are restored after each test.
    """

    keys_fn = os.path.join(str(tmp_path), "security_keys.txt")

    mocker.patch.object(renpy.savetoken, "token_dir", str(tmp_path))
    mocker.patch.object(renpy.savetoken, "signing_keys", [])
    mocker.patch.object(renpy.savetoken, "verifying_keys", [])
    mocker.patch.object(renpy.savetoken, "should_upgrade", True)

    renpy.savetoken.create_token(keys_fn)
    renpy.savetoken.load_tokens(keys_fn)

    assert renpy.savetoken.signing_keys


def test_unsigned_persistent_accepted_during_upgrade(tokens):
    """
    The startup merge of pre-token persistent files has no signatures, so it must pass while the upgrade is active.
    """

    assert renpy.savetoken.check_persistent(DATA, "")


def test_unsigned_persistent_rejected_after_finish_upgrade(tokens):
    """
    Once the startup merge is done, unsigned persistent data, such as a later sync download, must be rejected
    even though the game's first session is still running.
    """

    renpy.savetoken.finish_upgrade()

    assert not renpy.savetoken.should_upgrade
    assert not renpy.savetoken.check_persistent(DATA, "")


def test_signed_persistent_accepted_after_finish_upgrade(tokens):
    """
    Data signed by a trusted key is still accepted after the upgrade period ends, and a signature over different
    data is not.
    """

    renpy.savetoken.finish_upgrade()

    signatures = renpy.savetoken.sign_data(DATA)

    assert signatures
    assert renpy.savetoken.check_persistent(DATA, signatures)
    assert not renpy.savetoken.check_persistent(b"other data", signatures)


def test_untrusted_signature_rejected_after_finish_upgrade(tokens, tmp_path):
    """
    A valid signature from a key that is not in the trusted set, such as one from another device's sync upload, is
    rejected once the upgrade period has ended.
    """

    renpy.savetoken.finish_upgrade()

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other_keys_fn = str(other_dir / "security_keys.txt")

    trusted_signing_keys = list(renpy.savetoken.signing_keys)
    trusted_verifying_keys = list(renpy.savetoken.verifying_keys)

    renpy.savetoken.create_token(other_keys_fn)
    renpy.savetoken.load_tokens(other_keys_fn)

    untrusted_signatures = renpy.savetoken.sign_data(DATA)
    assert untrusted_signatures
    assert renpy.savetoken.verify_data(DATA, untrusted_signatures, check_verifying=False)

    assert not set(renpy.savetoken.signing_keys) & set(trusted_signing_keys)

    renpy.savetoken.signing_keys[:] = trusted_signing_keys
    renpy.savetoken.verifying_keys[:] = trusted_verifying_keys

    assert not renpy.savetoken.check_persistent(DATA, untrusted_signatures)


def test_finish_upgrade_without_token_dir_keeps_exemption(mocker):
    """
    With no token directory (no save directory), there are no keys, so clearing the exemption would reject all
    persistent data. It must stay in effect.
    """

    mocker.patch.object(renpy.savetoken, "token_dir", None)
    mocker.patch.object(renpy.savetoken, "signing_keys", [])
    mocker.patch.object(renpy.savetoken, "verifying_keys", [])
    mocker.patch.object(renpy.savetoken, "should_upgrade", True)

    renpy.savetoken.finish_upgrade()

    assert renpy.savetoken.should_upgrade
    assert renpy.savetoken.check_persistent(DATA, "")


def test_signing_and_verifying_keys_are_cached_and_cleared(tmp_path, mocker):
    """Repeated sign_data/verify_data/get_save_token_keys calls reuse cached key objects until load_tokens reloads."""
    sk = ecsign.SigningKey.generate()
    tokens = tmp_path / "tokens"
    tokens.write_text(savetoken.encode_line("signing-key", sk.to_der()))
    savetoken.load_tokens(tokens)

    from_der_sk = mocker.spy(ecsign.SigningKey, "from_der")
    from_der_vk = mocker.spy(ecsign.VerifyingKey, "from_der")

    sig1 = savetoken.sign_data(DATA)
    sig2 = savetoken.sign_data(DATA)
    keys = savetoken.get_save_token_keys()
    assert from_der_sk.call_count == 0
    assert len(keys) == 1

    assert savetoken.verify_data(DATA, sig1)
    assert savetoken.verify_data(DATA, sig2)
    assert from_der_vk.call_count == 1

    # Direct insertion into signing_keys lazily populates the cache once.
    second = ecsign.SigningKey.generate()
    savetoken.signing_keys.append(second.to_der())
    savetoken.sign_data(DATA)
    savetoken.sign_data(DATA)
    assert from_der_sk.call_count == 1

    # Reloading clears both caches.
    tokens.write_text(savetoken.encode_line("signing-key", second.to_der()))
    savetoken.load_tokens(tokens)
    assert len(savetoken._loaded_verifiers) == 0
    assert list(savetoken._loaded_signers) == [second.to_der()]
