"""
PrePro Auto Python SDK.

A tiny client so developers can drive the whole preprocessing flow from code
instead of curl/Swagger:

    from prepro_auto_client import PreProAuto

    pq = PreProAuto("http://localhost:8000")
    job = pq.upload("data.csv")
    job.profile()
    job.run_stage("missing_values")
    for card in job.decisions(stage="missing_values"):
        if card["status"] == "pending":
            job.approve(card["id"])
    job.execute("missing_values")
    job.download_clean("data_clean.csv")
    job.download_pipeline("data_pipeline.py")

Only depends on `requests` (or falls back to urllib if requests isn't present),
so it stays light.
"""

from __future__ import annotations

import json
import urllib.request
import urllib.error


class PreProAutoError(Exception):
    pass


class _HTTP:
    """Minimal HTTP helper using urllib (no hard dependency on requests)."""

    def __init__(self, base_url: str):
        self.base = base_url.rstrip("/")

    def _url(self, path: str) -> str:
        return f"{self.base}{path}"

    def request(self, method: str, path: str, json_body=None,
                files=None, raw=False):
        url = self._url(path)
        data = None
        headers = {}

        if files is not None:
            # multipart/form-data for file upload
            boundary = "----prepro_autosdkboundary"
            body = []
            for field, (fname, content, ctype) in files.items():
                body.append(f"--{boundary}".encode())
                body.append(
                    f'Content-Disposition: form-data; name="{field}"; '
                    f'filename="{fname}"'.encode())
                body.append(f"Content-Type: {ctype}".encode())
                body.append(b"")
                body.append(content)
            for k, v in (json_body or {}).items():
                body.append(f"--{boundary}".encode())
                body.append(f'Content-Disposition: form-data; name="{k}"'.encode())
                body.append(b"")
                body.append(str(v).encode())
            body.append(f"--{boundary}--".encode())
            data = b"\r\n".join(body)
            headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        elif json_body is not None:
            data = json.dumps(json_body).encode()
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req) as resp:
                payload = resp.read()
                if raw:
                    return payload
                return json.loads(payload) if payload else {}
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            raise PreProAutoError(f"{e.code} {e.reason}: {detail}")
        except urllib.error.URLError as e:
            raise PreProAutoError(f"Could not reach {url}: {e.reason}")


class Job:
    """Handle to a single dataset job."""

    def __init__(self, client: "PreProAuto", job_id: str):
        self._c = client
        self.id = job_id

    # ── pipeline ───────────────────────────────────────────
    def profile(self) -> dict:
        return self._c._http.request("POST", f"/api/v1/datasets/{self.id}/profile")

    def preview(self, rows: int = 10) -> dict:
        return self._c._http.request(
            "GET", f"/api/v1/datasets/{self.id}/preview?rows={rows}")

    def run_stage(self, stage: str, **params) -> dict:
        q = "&".join(f"{k}={v}" for k, v in params.items())
        path = f"/api/v1/datasets/{self.id}/stages/{stage}"
        if q:
            path += f"?{q}"
        return self._c._http.request("POST", path)

    def decisions(self, stage: str | None = None, status: str | None = None) -> list:
        path = f"/api/v1/datasets/{self.id}/decisions"
        qs = []
        if stage:
            qs.append(f"stage={stage}")
        if status:
            qs.append(f"status={status}")
        if qs:
            path += "?" + "&".join(qs)
        return self._c._http.request("GET", path)

    def approve(self, decision_id: str, params: dict | None = None) -> dict:
        return self._c._http.request(
            "POST", f"/api/v1/decisions/{decision_id}/approve",
            json_body={"params": params} if params else {})

    def override(self, decision_id: str, action: str,
                 params: dict | None = None, reason: str | None = None) -> dict:
        return self._c._http.request(
            "POST", f"/api/v1/decisions/{decision_id}/override",
            json_body={"action": action, "params": params, "reason": reason})

    def skip(self, decision_id: str) -> dict:
        return self._c._http.request(
            "POST", f"/api/v1/decisions/{decision_id}/skip")

    def approve_all(self, stage: str | None = None) -> int:
        """Convenience: approve every pending card (optionally for one stage)."""
        n = 0
        for card in self.decisions(stage=stage, status="pending"):
            self.approve(card["id"])
            n += 1
        return n

    def execute(self, stage: str) -> dict:
        return self._c._http.request(
            "POST", f"/api/v1/datasets/{self.id}/stages/{stage}/execute")

    def queue(self) -> dict:
        return self._c._http.request("GET", f"/api/v1/datasets/{self.id}/queue")

    # ── exports ────────────────────────────────────────────
    def download_clean(self, path: str, fmt: str = "csv") -> str:
        data = self._c._http.request(
            "GET", f"/api/v1/datasets/{self.id}/export/data?format={fmt}", raw=True)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def download_audit(self, path: str) -> str:
        data = self._c._http.request(
            "GET", f"/api/v1/datasets/{self.id}/export/audit", raw=True)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def download_pipeline(self, path: str) -> str:
        data = self._c._http.request(
            "GET", f"/api/v1/datasets/{self.id}/export/pipeline", raw=True)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def __repr__(self) -> str:
        return f"<PrePro Auto Job {self.id}>"


class PreProAuto:
    """PrePro Auto API client."""

    def __init__(self, base_url: str = "http://localhost:8000"):
        self._http = _HTTP(base_url)

    def health(self) -> dict:
        return self._http.request("GET", "/api/v1/health")

    def upload(self, file_path: str, domain: str = "general") -> Job:
        with open(file_path, "rb") as f:
            content = f.read()
        fname = file_path.replace("\\", "/").split("/")[-1]
        ext = fname.rsplit(".", 1)[-1].lower()
        ctype = {
            "csv": "text/csv", "json": "application/json",
            "parquet": "application/octet-stream",
            "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        }.get(ext, "application/octet-stream")
        resp = self._http.request(
            "POST", "/api/v1/datasets/upload",
            json_body={"domain": domain},
            files={"file": (fname, content, ctype)},
        )
        return Job(self, resp["job_id"])

    def job(self, job_id: str) -> Job:
        """Get a handle to an existing job."""
        return Job(self, job_id)
