"""Client de l'API ImmoPrix utilisé par l'application Streamlit.

Toute la logique d'estimation reste dans l'API : l'interface ne charge jamais le modèle.
Les erreurs sont converties en `ApiError` avec un message lisible par un agent.
"""

import time
from typing import Any

import httpx


class ApiError(Exception):
    def __init__(self, message: str, status: int | None = None, errors: list | None = None):
        super().__init__(message)
        self.status = status
        self.errors = errors or []


class ApiClient:
    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        admin_key: str = "",
        timeout: float = 90.0,  # Render gratuit : jusqu'à ~1 min au réveil du service
        http: httpx.Client | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.admin_key = admin_key
        self._http = http or httpx.Client(base_url=self.base_url, timeout=timeout)

    def _request(
        self,
        method: str,
        path: str,
        key: str | None = None,
        request_id: str | None = None,
        **kwargs,
    ) -> Any:
        headers = {"X-API-Key": key} if key else {}
        if request_id:  # identifiant repris par l'API dans son journal
            headers["X-Request-ID"] = request_id
        try:
            response = self._http.request(method, path, headers=headers, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(f"API injoignable ({self.base_url}) : {exc}") from exc
        if response.status_code >= 400:
            try:
                body = response.json()
            except ValueError:
                body = {}
            detail = body.get("detail", response.text[:200])
            messages = {
                401: "Clé d'API refusée : vérifier API_KEY (ou ADMIN_API_KEY) dans .env.",
                429: "Trop de requêtes : réessayer dans une minute.",
            }
            raise ApiError(
                messages.get(response.status_code, str(detail)),
                status=response.status_code,
                errors=body.get("errors", []),
            )
        return response.json()

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def model_info(self) -> dict[str, Any]:
        return self._request("GET", "/model-info", self.api_key)

    def predict(self, features: dict[str, float]) -> dict[str, Any]:
        return self._request("POST", "/predict", self.api_key, json=features)

    def explain(self, features: dict[str, float]) -> dict[str, Any]:
        return self._request("POST", "/explain", self.api_key, json=features)

    def predict_batch(
        self, rows: list[dict[str, float]], chunk_size: int = 1000
    ) -> list[dict[str, Any]]:
        """Estime une liste de biens, par paquets (limite de taille des requêtes de l'API)."""
        out: list[dict[str, Any]] = []
        for start in range(0, len(rows), chunk_size):
            body = {"items": rows[start : start + chunk_size]}
            out += self._request("POST", "/predict/batch", self.api_key, json=body)["predictions"]
        return out

    def predict_batch_once(self, rows: list[dict[str, float]], request_id: str) -> list[dict]:
        """Une seule requête /predict/batch, avec un identifiant choisi (pour le retour des
        vrais prix)."""
        body = {"items": rows}
        return self._request("POST", "/predict/batch", self.api_key, request_id, json=body)[
            "predictions"
        ]

    def send_feedback(
        self, request_id: str, actual: list[float], retries: int = 10, wait_s: float = 1.0
    ) -> dict[str, Any]:
        """Vrais prix des biens d'une requête. Le journal est écrit juste après la réponse
        d'estimation : une requête encore absente (404) est réessayée."""
        body = {"request_id": request_id, "actual": actual}
        for attempt in range(retries):
            try:
                return self._request("POST", "/admin/feedback", self.admin_key, json=body)
            except ApiError as exc:
                if exc.status != 404 or attempt == retries - 1:
                    raise
                time.sleep(wait_s)
        raise AssertionError("inaccessible")  # pragma: no cover

    def monitoring(
        self,
        since: str | None = None,
        request_prefix: str | None = None,
        max_rows: int = 200_000,
        page_size: int = 5000,
    ) -> list[dict]:
        """Prédictions et vrais prix connus (clé d'administration), ordre chronologique."""
        params: dict[str, Any] = {"since": since, "request_prefix": request_prefix}
        params = {k: v for k, v in params.items() if v is not None}
        items: list[dict] = []
        while len(items) < max_rows:
            limit = min(page_size, max_rows - len(items))
            page = self._request(
                "GET",
                "/admin/monitoring",
                self.admin_key,
                params=params | {"limit": limit, "offset": len(items)},
            )
            items += page["items"]
            if len(page["items"]) < limit:
                break
        return items

    def predictions_log(self, max_rows: int = 5000, page_size: int = 1000) -> list[dict]:
        """Journal des prédictions (clé d'administration), les plus récentes d'abord."""
        items: list[dict] = []
        while len(items) < max_rows:
            limit = min(page_size, max_rows - len(items))
            page = self._request(
                "GET",
                "/admin/predictions",
                self.admin_key,
                params={"limit": limit, "offset": len(items)},
            )
            items += page["items"]
            if len(page["items"]) < limit:
                break
        return items
