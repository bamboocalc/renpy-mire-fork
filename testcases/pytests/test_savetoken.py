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

import pytest

from renpy import ecsign, savetoken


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
