# Running the daily job on GitHub Actions

The Docker `worker` runs `fso daily` twice a day on your laptop, so it only runs while the laptop is on.
`.github/workflows/daily.yml` runs the same job on GitHub's servers instead, against a hosted Postgres
database. The repository is public, so Actions minutes are free. Nothing here has been set up yet. Until the
`DATABASE_URL` secret exists, the workflow starts, says it is skipping, and stops.

## What you need to do (about 20 minutes)

### 1. Create a hosted Postgres database

Either of these free tiers works. The database is about 290 MB today (mostly the 10 years of USDA prices).
Each weekly retrain adds about 2 MB of saved model, so you'll want to delete old `model_run` rows now and then.

- **Neon** (https://neon.tech): free tier, 0.5 GB. Create a project and pick a US region (Postgres 16 or newer).
- **Supabase** (https://supabase.com): free tier, 500 MB. Create a project, then Settings > Database.

Copy the connection string. It looks like `postgresql://user:password@host/dbname?sslmode=require`. Change
the start to `postgresql+psycopg://` (that tells SQLAlchemy which driver to use). On Supabase, use the
"Session pooler" string, because GitHub runners can't reach its IPv6-only direct address. On Neon, turn
"Connection pooling" off in the Connect dialog: the direct host (no `-pooler` in its name) is the one to use for
the copy in step 2, and works for the daily job too.

### 2. Copy your local database into it

This keeps the 10-year history, so nothing needs to be backfilled again. In PowerShell, from the repo folder, with
Docker Desktop running, paste your connection string (either form works):

```powershell
.\scripts\move-to-hosted-db.ps1 -Url "postgresql://user:password@host/dbname?sslmode=require"
```

It stops the local worker, dumps the local database, restores it into the hosted one (replacing any tables already
there, so it is safe to run again), deletes the dump file, and
prints `fso db-info` for both databases so you can check that the row counts match. It ends by printing the exact
`DATABASE_URL` value for step 3. If PowerShell refuses to run scripts, run `Set-ExecutionPolicy -Scope Process
Bypass` in the same window first.

<details><summary>The same steps by hand</summary>

Use the plain `postgresql://` form of the URL here, without `+psycopg`.

```powershell
docker compose exec -T db pg_dump -U fso -Fc -f /tmp/fso.dump fso
docker compose cp db:/tmp/fso.dump fso.dump
docker run --rm -v "${PWD}:/work" postgres:16 pg_restore --clean --if-exists --no-owner --no-privileges -d "<url>" /work/fso.dump
Remove-Item fso.dump
```
</details>

You can check the hosted database from your laptop at any time:

```powershell
docker compose run --rm -e "DATABASE_URL=<postgresql+psycopg://... url>" api fso db-info
```

### 3. Add the repository secrets

In GitHub, open the repository's Settings > Secrets and variables > Actions > New repository secret, and add:

| Secret | Value |
|---|---|
| `DATABASE_URL` | the `postgresql+psycopg://...` string from step 1 |
| `BLS_API_KEY`, `AMS_API_KEY`, `EIA_API_KEY` | the same values as in your `.env` |
| `KROGER_CLIENT_ID`, `KROGER_CLIENT_SECRET` | the same values as in your `.env` |

Secrets are never shown in logs, and pull requests from forks can't read them.

### 4. Test it

Open Actions > daily > Run workflow. The run's summary page shows `fso db-info` (size and row counts) and the
`fso diagnose` report. If the run fails, GitHub emails you (the default for your account under Settings >
Notifications > Actions). Once it works, stop
the local worker so the two don't both write to the database (`docker compose stop worker`). You can also point
your local `.env` `DATABASE_URL` at the hosted database, so `fso show` and the API read the same data.

## What the workflow does

- 14:00 UTC every day: `fso daily --collect-only --strict`, which ingests every source, including the day's Kroger
  prices, and stops there.
- 22:00 UTC every day: `fso daily --strict`, which ingests again and writes the predictions. By then most of the
  day's USDA reports are in. GitHub starts scheduled runs late (2.5 to 8 hours so far), so the new prices show up
  in the evening, US time. They are dated by the US Central calendar day (`TIMEZONE`), not the UTC one.
- 16:00 UTC on Sundays: `fso daily --retrain --strict`, which also predicts with the new model.
- Neon's free plan allows 5 GB of downloads a month and shuts the database off when they run out. So predicting
  loads only the recent history it needs, and only the Sunday retrain loads all of it (about 90 MB).
- `--strict` marks the run failed when any source failed (a source with no key is skipped, not failed). A run that
  predicts also fails when there is no prediction for today, when an item or region that had a prediction the day
  before has none (reported once, on the day it drops out), or when a source keeps answering but has sent nothing
  new for longer than it normally takes (`STALE_AFTER_DAYS` in fso/pipeline.py; repeated weekly while it lasts).
  Each problem is listed at the top of the run's page on GitHub. The other sources still run first, as in the
  worker, and the health report still goes on the summary page. A one-off failure (a government API down for an
  hour) usually fixes itself on the next run.
- Each run that predicts also scores the stored predictions against any BLS month that has just been published (see
  docs/methodology.md, section 3b). When a newly scored month shows the model drifting, `--strict` fails that run
  with "accuracy drift: ..." so GitHub emails you. It warns once per month, on the day the BLS price lands.
- On Sundays (and whenever you start a run with "Retrain the model" ticked) the last 12 months are replayed for
  the accuracy page, about a minute. The summary page shows `fso accuracy`.
- After each run, `fso prune --keep-models 4` drops the saved model file (about 2 MB) from all but the 4 newest
  models, so the free 0.5 GB doesn't fill up. Their metrics and the predictions they made are kept.
- GitHub turns off scheduled workflows in a public repository after 60 days without a commit. The Sunday run
  re-enables the workflow through the API, which resets that clock without pushing anything. If it ever does get
  turned off, Actions > daily shows an "Enable workflow" button.
- Runs never overlap (a `concurrency` group).
- `tests.yml` runs `pytest` on every pull request and on pushes to main, including the end-to-end test against
  a throwaway Postgres (init-db, train, predict, API), which is the same path the daily job takes.

## Hosting the web page

`render.yaml` puts the web page and API on [Render](https://render.com)'s free plan, so you can open it on your
phone anywhere. It reads and writes the same Neon database as the daily job, so nothing else moves. The free plan
needs no credit card. Its catch: after 15 minutes with no visits the app goes to sleep, and the next visit takes
about a minute to wake it. After that it is quick again.

Because the address is public, set a password (`APP_PASSWORD`). The page then asks for it once per browser (type
anything as the user name). Without it, anyone who finds the address could post prices or use up your Kroger key.

### Set it up (about 10 minutes)

1. Sign up at https://dashboard.render.com/register with "GitHub", and let Render see the
   `fruit-salad-optimizer` repository (all repositories, or just this one).
2. Open https://dashboard.render.com/blueprint/new, pick `aksanford/fruit-salad-optimizer`, give the Blueprint a
   name (anything), and Render reads `render.yaml`. It asks for four values:

   | Variable | Value |
   |---|---|
   | `DATABASE_URL` | the same `postgresql+psycopg://...` value as the GitHub secret (Neon's direct host, no `-pooler`) |
   | `APP_PASSWORD` | a password you make up for the page |
   | `KROGER_CLIENT_ID`, `KROGER_CLIENT_SECRET` | the same values as in your `.env` |

3. Click "Deploy Blueprint". The first build takes about 5 minutes. The app's address is at the top of its page
   in the dashboard, like `https://fruit-salad-optimizer-xxxx.onrender.com`.
4. Open that address on your phone, enter the password, and use "Add to Home Screen" if you want an app icon.

Every merge to main that changes the app redeploys it by itself. To change a value later, open the service in the
dashboard and go to Environment. Your laptop keeps working as before (`docker compose up api`, no password).
