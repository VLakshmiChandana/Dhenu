from app.core.security import create_token, decode_token, hash_password, verify_password


def test_password_hash_roundtrip():
    h = hash_password("farmer#secret123")
    assert h != "farmer#secret123"
    assert verify_password("farmer#secret123", h)
    assert not verify_password("wrong", h)


def test_password_hashes_are_salted():
    a = hash_password("same-password")
    b = hash_password("same-password")
    assert a != b


def test_jwt_roundtrip():
    token = create_token("user-123", "access", ["farmer"])
    payload = decode_token(token)
    assert payload["sub"] == "user-123"
    assert payload["type"] == "access"
    assert payload["roles"] == ["farmer"]


def test_expired_token_rejected():
    import jwt

    from app.core.config import settings

    token = jwt.encode({"sub": "x", "type": "access", "exp": 0}, settings.secret_key, algorithm="HS256")
    try:
        decode_token(token)
    except jwt.ExpiredSignatureError:
        return
    raise AssertionError("expired token should raise")
