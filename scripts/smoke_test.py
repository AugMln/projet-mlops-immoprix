"""Test de fumée d'une API ImmoPrix déployée (conteneur de la CI, ou Render dans le CD).

    python scripts/smoke_test.py --url http://127.0.0.1:8000 [--ui-url http://127.0.0.1:8501]
                                 [--expect-version 3] [--expect-commit SHA] [--wait 900]

Avec --expect-commit, attend que /health affiche ce commit (redéploiement Render terminé)
avant de vérifier. Les requêtes portent un identifiant `smoke-…` (en-tête X-Request-ID) :
elles sont reconnaissables dans le journal des prédictions et exclues du suivi du drift.

Clés lues dans les variables d'environnement API_KEY et ADMIN_API_KEY (jamais en argument,
pour ne pas les exposer dans les logs). Bibliothèque standard uniquement : lançable sans
installer le projet. Code de sortie 1 si une vérification échoue.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable

RUN_ID = f"smoke-{uuid.uuid4().hex[:12]}"

HOUSE = {
    "MedInc": 8.3,
    "HouseAge": 41.0,
    "AveRooms": 6.98,
    "AveBedrms": 1.02,
    "Population": 322.0,
    "AveOccup": 2.56,
    "Latitude": 37.88,
    "Longitude": -122.23,
}


def call(
    method: str, url: str, body: dict | None = None, headers: dict | None = None
) -> tuple[int, dict | str]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    req.add_header("X-Request-ID", RUN_ID)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            status, raw = resp.status, resp.read().decode()
    except urllib.error.HTTPError as err:
        status, raw = err.code, err.read().decode()
    try:
        return status, json.loads(raw)
    except json.JSONDecodeError:
        return status, raw


def same_commit(served: str | None, expected: str) -> bool:
    """Compare deux SHA, l'un pouvant être abrégé."""
    return bool(served) and (served.startswith(expected) or expected.startswith(served))


def wait_until_up(url: str, wait_s: float, commit: str | None = None) -> None:
    """Attend que l'URL réponde 200 (démarrage du conteneur, réveil ou redéploiement Render),
    et, si `commit` est donné, que /health affiche ce commit."""
    deadline, last = time.monotonic() + wait_s, None
    while True:
        try:
            status, body = call("GET", url)
            served = body.get("commit") if isinstance(body, dict) else None
            if status == 200 and (commit is None or same_commit(served, commit)):
                return
            if commit and status == 200 and served != last:
                print(f"  commit servi : {served or 'inconnu'} (attendu {commit[:7]})", flush=True)
                last = served
        except (urllib.error.URLError, OSError):
            pass
        if time.monotonic() > deadline:
            what = f"commit {commit[:7]} toujours pas en ligne" if commit else "pas de réponse 200"
            raise TimeoutError(f"{url} : {what} après {wait_s:.0f} s")
        time.sleep(10)


class Checks:
    def __init__(self) -> None:
        self.results: list[tuple[str, bool, str]] = []

    def run(self, name: str, check: Callable[[], str]) -> None:
        try:
            detail, ok = check(), True
        except Exception as exc:  # une vérification ratée ne doit pas masquer les suivantes
            detail, ok = f"{type(exc).__name__}: {exc}", False
        self.results.append((name, ok, detail))
        print(f"[{'OK' if ok else 'ÉCHEC'}] {name} — {detail}", flush=True)

    @property
    def ok(self) -> bool:
        return all(ok for _, ok, _ in self.results)

    def summary_markdown(self, title: str) -> str:
        rows = "\n".join(
            f"| {'✅' if ok else '❌'} | {name} | {detail.replace('|', '/')} |"
            for name, ok, detail in self.results
        )
        return f"### {title}\n\n| | Vérification | Détail |\n|---|---|---|\n{rows}\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True, help="URL de base de l'API")
    parser.add_argument("--ui-url", help="URL de l'interface Streamlit (facultatif)")
    parser.add_argument("--expect-version", type=int, help="version du modèle attendue")
    parser.add_argument("--expect-commit", help="commit git attendu dans /health")
    parser.add_argument("--wait", type=float, default=120, help="attente max du démarrage (s)")
    args = parser.parse_args()

    api = args.url.rstrip("/")
    api_key, admin_key = os.getenv("API_KEY", ""), os.getenv("ADMIN_API_KEY", "")
    auth = {"X-API-Key": api_key} if api_key else {}
    checks = Checks()
    state: dict = {}

    print(f"Attente de {api}/health (au plus {args.wait:.0f} s)…", flush=True)
    try:
        wait_until_up(f"{api}/health", args.wait, args.expect_commit)
    except TimeoutError as exc:
        print(f"[ÉCHEC] {exc}", flush=True)
        return 1

    def health() -> str:
        status, body = call("GET", f"{api}/health")
        assert status == 200 and body["status"] == "ok", (status, body)
        assert body["database_ok"], "journal des prédictions injoignable"
        if args.expect_version is not None:
            assert body["model_version"] == args.expect_version, (
                f"version servie {body['model_version']}, attendue {args.expect_version}"
            )
        commit = f", commit {body['commit'][:7]}" if body.get("commit") else ""
        return f"modèle v{body['model_version']} ({body['model_family']}){commit}, base OK"

    def rejects_missing_key() -> str:
        if not api_key:
            return "ignoré : API_KEY non fournie"
        status, _ = call("POST", f"{api}/predict", HOUSE)
        assert status == 401, f"statut {status} sans clé (401 attendu)"
        return "401 sans clé"

    def predict() -> str:
        status, body = call("POST", f"{api}/predict", HOUSE, auth)
        assert status == 200, (status, body)
        low, price, high = body["interval"]["lower"], body["price"], body["interval"]["upper"]
        assert 0 < low <= price <= high, (low, price, high)
        state["request_id"] = body["request_id"]
        interval = body["interval"]
        return f"{body['price_usd']:,} $ [{interval['lower_usd']:,} ; {interval['upper_usd']:,}]"

    def rejects_invalid_input() -> str:
        status, _ = call("POST", f"{api}/predict", HOUSE | {"Latitude": 99.0}, auth)
        assert status == 422, f"statut {status} (422 attendu)"
        return "422 pour une latitude hors Californie"

    def logged() -> str:
        if not admin_key:
            return "ignoré : ADMIN_API_KEY non fournie"
        assert "request_id" in state, "pas de prédiction à retrouver"
        for _ in range(10):  # le journal est écrit en tâche de fond, après la réponse
            status, body = call(
                "GET", f"{api}/admin/predictions?limit=20", headers={"X-API-Key": admin_key}
            )
            assert status == 200, (status, body)
            if any(r["request_id"] == state["request_id"] for r in body["items"]):
                return f"prédiction retrouvée ({body['total']} au total)"
            time.sleep(1)
        raise AssertionError("prédiction absente du journal")

    def metrics() -> str:
        status, body = call("GET", f"{api}/metrics")
        assert status == 200 and "immoprix_predictions_total" in str(body), status
        return "compteur de prédictions exposé"

    def ui() -> str:
        url = f"{args.ui_url.rstrip('/')}/_stcore/health"
        wait_until_up(url, args.wait)
        return "interface Streamlit en ligne"

    checks.run("Santé de l'API", health)
    checks.run("Clé d'API exigée", rejects_missing_key)
    checks.run("Estimation", predict)
    checks.run("Validation des entrées", rejects_invalid_input)
    checks.run("Journal des prédictions", logged)
    checks.run("Métriques", metrics)
    if args.ui_url:
        checks.run("Interface", ui)

    if summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as f:
            f.write(checks.summary_markdown(f"Test de fumée — {api}"))
    print("Test de fumée réussi" if checks.ok else "Test de fumée en échec", flush=True)
    return 0 if checks.ok else 1


if __name__ == "__main__":
    sys.exit(main())
