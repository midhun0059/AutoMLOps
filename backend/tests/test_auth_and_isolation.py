"""Tests for Module 1 (Authentication) & Multi-User Resource Ownership Isolation."""

from __future__ import annotations

from tests.conftest import register_and_login


def test_auth_lifecycle(client):
    reg = client.post(
        "/api/auth/register",
        json={
            "username": "alice_ml",
            "email": "alice@example.com",
            "password": "Password123!",
            "full_name": "Alice ML",
        },
    )
    assert reg.status_code == 201
    token = reg.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    me = client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["username"] == "alice_ml"

    # Unauthenticated request rejected
    unauth = client.get("/api/projects")
    assert unauth.status_code == 401

    # Wrong password rejected
    bad_login = client.post(
        "/api/auth/login",
        json={"username_or_email": "alice_ml", "password": "wrong"},
    )
    assert bad_login.status_code == 401

    # Change password works
    cp = client.post(
        "/api/auth/change-password",
        headers=headers,
        json={"current_password": "Password123!", "new_password": "NewPassword456!"},
    )
    assert cp.status_code == 200

    new_login = client.post(
        "/api/auth/login",
        json={"username_or_email": "alice@example.com", "password": "NewPassword456!"},
    )
    assert new_login.status_code == 200


def test_multiuser_isolation(client):
    h1 = register_and_login(client, "user_one", "u1@example.com")
    h2 = register_and_login(client, "user_two", "u2@example.com")

    # User 1 creates a project and sample dataset
    p1 = client.post("/api/projects", headers=h1, json={"name": "User1 Private Project"}).json()
    ds1 = client.post(
        "/api/datasets/sample",
        headers=h1,
        json={"project_id": p1["id"], "sample_type": "classification"},
    ).json()

    # User 2 cannot list or read User 1's project or dataset
    u2_projects = client.get("/api/projects", headers=h2).json()["items"]
    assert all(p["id"] != p1["id"] for p in u2_projects)

    assert client.get(f"/api/projects/{p1['id']}", headers=h2).status_code == 403
    assert client.get(f"/api/datasets/{ds1['id']}", headers=h2).status_code == 403
    assert client.get(f"/api/datasets/{ds1['id']}/explore", headers=h2).status_code == 403
    assert client.delete(f"/api/projects/{p1['id']}", headers=h2).status_code == 403
