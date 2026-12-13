"""One consumer per data directory, protected by the runtime process lock."""

from datetime import UTC, datetime
from uuid import uuid4

from avito_worker.application.operations import current
from avito_worker.domain.errors import StaleRevisionError


def now():
    return datetime.now(UTC).isoformat()


def enqueue(conn, item, kind, *, bundle=None, group=None, frame=None, manual=False):
    key = uuid4().hex
    timestamp = now()
    photo, mode = frame or (None, None)
    result = conn.execute(
        """
        INSERT INTO compute_jobs(id,owner_id,item_id,revision,kind,bundle,group_no,
            photo_id,frame,manual,created_at,updated_at)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING
    """,
        (
            key,
            item.owner_id,
            str(item.id),
            item.revision,
            kind,
            bundle or key,
            group,
            str(photo) if photo else None,
            mode,
            manual,
            timestamp,
            timestamp,
        ),
    )
    return key if result.rowcount else None


def checkpoint(conn, item, run_id=None):
    op = current.get()
    if op and op.tracking:
        updated = conn.execute(
            """UPDATE compute_jobs SET revision=?,run_id=?,updated_at=?
          WHERE id=? AND item_id=? AND status='running' AND attempts=?""",
            (
                item.revision,
                str(run_id) if run_id else None,
                now(),
                op.id,
                str(item.id),
                op.attempt,
            ),
        )
        if not updated.rowcount:
            raise StaleRevisionError("Lost job ownership")


class Jobs:
    def __init__(self, db, owner):
        self.db = db
        self.owner = owner

    def submit(self, items, kind, frame=None, manual=False):
        bundle = uuid4().hex
        with self.db.transaction() as conn:
            keys = []
            for group, item in items:
                if item.owner_id != self.owner:
                    raise StaleRevisionError("Wrong owner")
                key = enqueue(
                    conn, item, kind, bundle=bundle, group=group, frame=frame, manual=manual
                )
                if key:
                    keys.append(key)
            return keys

    def recover(self):
        # Called only after taking the exclusive polling lock. Never replay a send.
        with self.db.transaction() as conn:
            conn.execute(
                """UPDATE compute_jobs SET status='uncertain',
              error_code='delivery_uncertain',updated_at=? WHERE owner_id=? AND status='sending'""",
                (now(), self.owner),
            )
            rows = conn.execute(
                """SELECT j.*,s.stage,s.status AS stage_status
                FROM compute_jobs j LEFT JOIN stage_runs s ON s.id=j.run_id
                WHERE j.owner_id=? AND j.status='running'""",
                (self.owner,),
            ).fetchall()
            for row in rows:
                external = row["stage"] == "recognition" and row["stage_status"] != "succeeded"
                conn.execute(
                    """UPDATE stage_runs SET status='failed',invalidated=1,
                  error_code='interrupted',finished_at=? WHERE id=? AND status='running'""",
                    (now(), row["run_id"]),
                )
                code = None
                if external:
                    code = "provider_uncertain"
                elif row["recoveries"] >= 2:
                    code = "interrupted"
                conn.execute(
                    """UPDATE compute_jobs SET status=?,error_code=?,updated_at=?,
                    recoveries=recoveries+1,run_id=NULL WHERE id=?""",
                    ("failed" if code else "queued", code, now(), row["id"]),
                )
            return len(rows)

    def pending(self):
        with self.db.transaction(write=False) as conn:
            return [
                dict(row)
                for row in conn.execute(
                    """
                SELECT * FROM compute_jobs WHERE owner_id=? AND status IN ('queued','ready')
                AND bundle=(SELECT bundle FROM compute_jobs WHERE owner_id=?
                  AND status IN ('queued','ready') ORDER BY seq LIMIT 1)
                ORDER BY seq""",
                    (self.owner, self.owner),
                )
            ]

    def transition(self, job, status, code=None, metrics=None):
        allowed = {
            "queued": {"running"},
            "running": {"ready", "failed"},
            "ready": {"sending", "failed"},
            "sending": {"succeeded", "uncertain"},
        }
        if status not in allowed.get(job["status"], ()):
            raise ValueError("Invalid compute job transition")
        data = metrics or {}
        with self.db.transaction() as conn:
            row = conn.execute(
                """UPDATE compute_jobs SET status=?,updated_at=?,error_code=?,
              attempts=attempts+?,duration_ms=coalesce(?,duration_ms),cpu_ms=coalesce(?,cpu_ms),
              rss_mib=coalesce(?,rss_mib),child_cpu_ms=coalesce(?,child_cpu_ms),
              child_mib=coalesce(?,child_mib)
              WHERE id=? AND owner_id=? AND status=? AND attempts=? RETURNING *""",
                (
                    status,
                    now(),
                    code,
                    int(status == "running"),
                    *(
                        data.get(k)
                        for k in ("duration_ms", "cpu_ms", "rss_mib", "child_cpu_ms", "child_mib")
                    ),
                    job["id"],
                    self.owner,
                    job["status"],
                    job["attempts"],
                ),
            ).fetchone()
            if row is None:
                raise StaleRevisionError("Outdated compute job")
            return dict(row)

    def retry(self, key, update_id):
        with self.db.transaction() as conn:
            if not conn.execute(
                "INSERT INTO processed_updates VALUES (?, ?) ON CONFLICT DO NOTHING",
                (update_id, now()),
            ).rowcount:
                return None
            row = conn.execute(
                """SELECT j.id FROM compute_jobs j JOIN items i ON i.id=j.item_id
              WHERE j.owner_id=? AND j.status='failed' AND (?='' OR j.id=?)
                AND j.error_code != 'stale_revision' AND i.revision=j.revision
                AND i.status IN ('processing','needs_input','preliminary')
                AND NOT EXISTS (SELECT 1 FROM compute_jobs n
                  WHERE n.item_id=j.item_id AND n.seq>j.seq)
              ORDER BY j.updated_at DESC LIMIT 1""",
                (self.owner, key, key),
            ).fetchone()
            if not row:
                return None
            conn.execute(
                """UPDATE compute_jobs SET status='queued',updated_at=?,error_code=NULL,
                bundle=id,recoveries=0,run_id=NULL WHERE id=?""",
                (now(), row["id"]),
            )
            return row["id"]

    def health(self):
        with self.db.transaction(write=False) as conn:
            counts = dict(
                conn.execute(
                    """SELECT status,count(*) FROM compute_jobs
             WHERE owner_id=? GROUP BY status""",
                    (self.owner,),
                )
            )
            last = conn.execute(
                """SELECT * FROM compute_jobs WHERE owner_id=? AND duration_ms IS NOT NULL
              ORDER BY updated_at DESC LIMIT 1""",
                (self.owner,),
            ).fetchone()
            issues = conn.execute(
                """SELECT j.*, i.revision AS current_revision, i.status AS item_status
              FROM compute_jobs j JOIN items i ON i.id=j.item_id WHERE j.owner_id=?
              AND j.status IN ('failed','uncertain','running')
              AND NOT EXISTS(SELECT 1 FROM compute_jobs n WHERE n.item_id=j.item_id AND n.seq>j.seq)
              ORDER BY j.updated_at DESC LIMIT 5""",
                (self.owner,),
            ).fetchall()
            return counts, last, issues
