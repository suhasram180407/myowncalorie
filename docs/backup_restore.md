# PostgreSQL backup and restore (not tested locally)

PostgreSQL tooling and Docker are unavailable on this host, so these commands are operational guidance **not executed evidence**.

- Stop writers or use a consistent `pg_dump` snapshot. Export credentials through a secure environment or password file, never inline in shell history.
- Backup: `pg_dump --format=custom --no-owner --file=myowncal-$(date +%F).dump "$DATABASE_URL"` (use a PostgreSQL CLI-compatible URI; SQLAlchemy's `postgresql+psycopg://` prefix is not a libpq URI).
- Verify by restoring into a **new, empty** database with `pg_restore --no-owner --dbname="$RESTORE_DATABASE_URL" myowncal-YYYY-MM-DD.dump` and checking Alembic revision, user counts, meal counts, latest snapshots and access control.
- Do not overwrite the production database. Encrypt backups, limit file access, set retention/deletion rules and test the restore regularly. Meal images are not retained by the current analysis endpoint; future consented image storage needs a separate encrypted backup policy.
