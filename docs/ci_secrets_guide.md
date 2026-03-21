# GitHub Actions secrets & CI credentials

This guide covers every credential the CI/CD pipelines expect, where to
obtain each one, and exactly how to register it in GitHub.

---

## Overview of required secrets

| Secret name | Used by | Required for CI? | Notes |
|---|---|---|---|
| `CODECOV_TOKEN` | `ci.yml` — coverage upload | No (degrades gracefully) | Free at codecov.io |
| `MF_API_KEY` | Integration tests only | No | Free at portail-api.meteofrance.fr |
| `ECMWF_API_KEY` | Integration tests only | No | Requires ECMWF account |
| `ECMWF_API_EMAIL` | Integration tests only | No | Paired with above |

Unit tests — which are what CI runs by default — **require no secrets at all**.
The pipeline skips any test marked `@pytest.mark.integration` unless the
relevant secret is present. This means a developer can fork the repo and
get a green CI immediately with zero credential setup.

---

## Step 1 — Add secrets to GitHub

Go to your repository on GitHub:
```
Settings → Secrets and variables → Actions → New repository secret
```

Add each secret below using the exact name shown (names are case-sensitive).

---

## Secret details

### `CODECOV_TOKEN`

**Purpose:** Uploads test coverage reports to codecov.io so coverage trends
are tracked across PRs.

**How to get it:**
1. Go to [codecov.io](https://codecov.io) and sign in with GitHub.
2. Click **Add repository** and select `Algo-Energy-Trading`.
3. Copy the token shown on the setup page.

**If omitted:** The coverage upload step is skipped silently. All other CI
steps still pass.

---

### `MF_API_KEY`

**Purpose:** Allows integration tests to fetch real AROME (Application of
Research to Operations at Mesoscale) forecasts from the Météo-France public API.

**How to get it:**
1. Register at [portail-api.meteofrance.fr](https://portail-api.meteofrance.fr)
2. Create a free application and subscribe to the **AROME** product.
3. Copy the API key from the application dashboard.

**Local development:**
```bash
export MF_API_KEY=<your_key>
pytest -m integration tests/ingestion/
```

**If omitted:** All AROME integration tests are skipped automatically.

---

### `ECMWF_API_KEY` and `ECMWF_API_EMAIL`

**Purpose:** Integration tests that fetch real ECMWF (European Centre for
Medium-Range Weather Forecasts) HRES forecasts via the MARS API.

**How to get it:**
1. Register at [accounts.ecmwf.int](https://accounts.ecmwf.int)
2. Go to **API access** in your profile and copy your key and email.

**Academic access:** EPFL and most research institutions qualify for free
access — apply via the ECMWF open access programme.

**Local development:** Create `~/.ecmwfapirc`:
```json
{
  "url": "https://api.ecmwf.int/v1",
  "key": "<ECMWF_API_KEY>",
  "email": "<ECMWF_API_EMAIL>"
}
```
Then: `chmod 600 ~/.ecmwfapirc`

**If omitted:** All ECMWF integration tests are skipped.

---

## Step 2 — Environment protection for production

Create a GitHub Environment called `production` with required reviewers:
```
Settings → Environments → New environment → "production"
  ☑ Required reviewers: add your team lead
  ☑ Wait timer: 5 minutes
```

---

## Step 3 — Rotating secrets every 90 days

1. Generate a new key at the provider's dashboard
2. Update the GitHub secret **before** revoking the old key
3. Trigger a manual CI run to confirm the new key works
4. Revoke the old key

Never commit old or new keys to any branch — Git history is permanent.

---

## What CI runs without any secrets
```
✓ ruff lint check
✓ ruff format check
✓ mypy type checking
✓ pytest unit tests
✓ detect-secrets scan
✓ pip-audit dependency vulnerability check
```

---

## If a secret is accidentally committed

1. **Revoke it immediately** at the provider — treat it as compromised
2. Remove from Git history:
```bash
pip install git-filter-repo
git filter-repo --replace-text <(echo '<the_secret>==><REMOVED>')
git push --force-with-lease
```
3. Generate a new secret and add it to GitHub Secrets
4. Run `make secrets-baseline` to update the detect-secrets baseline
