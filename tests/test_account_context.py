"""Synthetic browser identity consistency and backwards-compatible REST checks."""

from genie.catalog import Profile

PASSWORD = "test-only correct horse battery"


async def test_rendered_account_binding_preserves_both_profiles(client):
    a = (
        await client.post(
            "/api/auth/signup",
            json={
                "name": "Synthetic A",
                "email": "synthetic-a@example.test",
                "password": PASSWORD,
                "profile": Profile(budget=1000).model_dump(),
            },
        )
    ).json()
    stale_headers = {"X-Twiggy-User": a["id"], "Sec-Fetch-Mode": "cors"}
    assert (await client.get("/api/me", headers=stale_headers)).json()["id"] == a["id"]
    assert (
        await client.post("/api/auth/logout?as_guest=true", headers=stale_headers)
    ).status_code == 200
    guest = (await client.get("/api/me")).json()
    assert guest["demo"] and guest["id"] != a["id"]
    b = (
        await client.post(
            "/api/auth/signup",
            headers={"X-Twiggy-User": guest["id"]},
            json={
                "name": "Synthetic B",
                "email": "synthetic-b@example.test",
                "password": PASSWORD,
                "profile": Profile(budget=2000).model_dump(),
            },
        )
    ).json()
    # Old rendered fields are no longer accepted by the new cookie's account.
    for response in (
        await client.get("/api/me", headers=stale_headers),
        await client.patch(
            "/api/me",
            headers=stale_headers,
            json={"name": "Stale form", "profile": Profile(budget=1000).model_dump()},
        ),
        await client.patch(
            "/api/me",
            headers={"Sec-Fetch-Site": "same-origin"},
            json={"name": "Old bundle"},
        ),
    ):
        assert response.status_code == 409
        assert response.json()["code"] == "ACCOUNT_CHANGED"
    current = (await client.get("/api/me")).json()
    assert current["id"] == b["id"]
    assert current["name"] == "Synthetic B"
    assert current["profile"]["budget"] == 2000
    response = await client.patch(
        "/api/me",
        headers={"X-Twiggy-User": b["id"], "Sec-Fetch-Mode": "cors"},
        json={"name": "Synthetic B saved"},
    )
    assert response.status_code == 200
    assert response.json()["name"] == "Synthetic B saved"
    # Existing programmatic REST clients do not have a rendered identity.
    response = await client.patch("/api/me", json={"name": "Synthetic B REST"})
    assert response.status_code == 200
    assert response.json()["name"] == "Synthetic B REST"
    # An ordinary logout without the opt-in still clears the session.
    assert (await client.post("/api/auth/logout")).status_code == 200
    assert (await client.get("/api/me")).status_code == 401
    response = await client.post(
        "/api/auth/login",
        json={"email": "synthetic-a@example.test", "password": PASSWORD},
    )
    assert response.status_code == 200
    assert response.json()["name"] == "Synthetic A"
    assert response.json()["profile"]["budget"] == 1000
