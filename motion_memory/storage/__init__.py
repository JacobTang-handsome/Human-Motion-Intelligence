"""Single trusted local process. Append-only per-owner revisions."""
import json
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from ..versioning import encode, digest
from ..schemas import Profile, VERSION, Origin, Provenance, Uncertainty

DDL = """
PRAGMA foreign_keys=ON;
PRAGMA secure_delete=ON;
CREATE TABLE IF NOT EXISTS owners(
 owner TEXT PRIMARY KEY, secret TEXT NOT NULL, consent TEXT NOT NULL, active INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS records(
 owner TEXT NOT NULL REFERENCES owners ON DELETE CASCADE,
 rev INTEGER NOT NULL, category TEXT NOT NULL, key TEXT NOT NULL,
 version INTEGER NOT NULL, written_ns INTEGER NOT NULL, body TEXT NOT NULL,
 hash TEXT NOT NULL, PRIMARY KEY(owner,rev), UNIQUE(owner,category,key,version));
CREATE INDEX IF NOT EXISTS scope ON records(owner,category,
 json_extract(body,'$.library'),json_extract(body,'$.sport'),json_extract(body,'$.kind'));
CREATE TRIGGER IF NOT EXISTS immutable BEFORE UPDATE ON records
 BEGIN SELECT RAISE(ABORT,'append only'); END;
CREATE TRIGGER IF NOT EXISTS retain BEFORE DELETE ON records
 WHEN EXISTS (SELECT 1 FROM owners WHERE owner=OLD.owner)
 BEGIN SELECT RAISE(ABORT,'use owner deletion'); END;
"""


def validate(data):
    if isinstance(data, dict):
        if data.get("schema_version",VERSION) != VERSION:
            raise ValueError("unsupported schema")
        if "provenance" in data:
            p = Provenance(**data["provenance"])
            Origin(p.kind)
            if not p.source:
                raise ValueError("source missing")
        if data.get("uncertainty") is not None:
            Uncertainty(**data["uncertainty"])
        for value in data.values():
            validate(value)
    elif isinstance(data,list):
        for x in data:
            validate(x)


class Store:
    def __init__(self, path: str):
        if str(path) != ":memory:":
            try:
                os.close(os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600))
            except FileExistsError:
                pass
        self._db = sqlite3.connect(path)
        self._db.executescript(DDL)

    def close(self):
        self._db.close()

    def register(self, profile: Profile, consent_id: str) -> str:
        owner = profile.athlete.athlete_id
        if not owner or not consent_id:
            raise ValueError("pseudonym and consent required")
        token = secrets.token_urlsafe(32)
        with self._db:
            self._db.execute("INSERT INTO owners VALUES (?,?,?,1)",(owner,digest(token),consent_id))
            self._append(owner,"profile",owner,profile)
            self._append(owner,"consent",consent_id,dict(active=True,provenance=profile.provenance))
        return token

    @contextmanager
    def _scope(self, owner, token, inactive=False):
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            row = self._db.execute("SELECT secret,active FROM owners WHERE owner=?",(owner,)).fetchone()
            if not row or not secrets.compare_digest(row[0],digest(token)) or not (inactive or row[1]):
                raise PermissionError("access denied")
            yield

    def revoke(self, owner: str, token: str):
        with self._scope(owner,token):
            self._db.execute("UPDATE owners SET active=0 WHERE owner=?",(owner,))
            self._append(owner,"consent",self._consent(owner),
                         dict(active=False,provenance=self._get(owner,"profile",owner)["provenance"]),True)

    def delete(self, owner: str, token: str):
        with self._scope(owner,token,True):
            self._db.execute("DELETE FROM owners WHERE owner=?",(owner,))

    def _consent(self, owner):
        return self._db.execute("SELECT consent FROM owners WHERE owner=?",(owner,)).fetchone()[0]

    def _append(self, owner, category, key, obj, repeat=False):
        if not key:
            raise ValueError("empty key")
        body = encode(obj)
        validate(json.loads(body))
        version = 1
        if repeat:
            version += self._db.execute("SELECT count(*) FROM records WHERE owner=? AND category=? AND key=?",
                                        (owner,category,key)).fetchone()[0]
        rev, prev = self._db.execute("SELECT rev,hash FROM records WHERE owner=? ORDER BY rev DESC LIMIT 1",
                                     (owner,)).fetchone() or (0,"")
        fields = (owner,rev+1,category,key,version,time.time_ns(),body)
        self._db.execute("INSERT INTO records VALUES(?,?,?,?,?,?,?,?)",(*fields,digest([prev,*fields])))
        return version

    def _get(self, owner, category, key):
        row = self._db.execute("SELECT body FROM records WHERE owner=? AND category=? AND key=? ORDER BY version DESC LIMIT 1",
                               (owner,category,key)).fetchone()
        if not row:
            raise KeyError((category,key))
        return json.loads(row[0])

    def _list(self, owner, category, **filters):
        sql = "SELECT body FROM records WHERE owner=? AND category=?"
        for name in filters:
            if name not in {"library","sport","kind","equipment_id","body_location","quality","condition","device_id","session_id"}:
                raise ValueError("unknown filter")
            sql += f" AND json_extract(body,'$.{name}')=?"
        return [json.loads(b) for b, in self._db.execute(sql+" ORDER BY rev",(owner,category,*filters.values()))]

    def export(self, owner: str, token: str, revision: int | None = None) -> dict:
        with self._scope(owner,token):
            records, prev = [], ""
            for row in self._db.execute("SELECT * FROM records WHERE owner=? ORDER BY rev",(owner,)):
                if revision is not None and row[1]>revision:
                    break
                if digest([prev,*row[:-1]]) != row[-1] or row[1]!=len(records)+1:
                    raise ValueError("audit chain broken")
                _,rev,category,key,v,t,body,prev = row
                records.append(dict(rev=rev,category=category,key=key,version=v,written_ns=t,
                                    body=json.loads(body),sha256=prev))
            if revision is not None and revision != len(records):
                raise ValueError("unknown revision")
            return dict(schema_version=VERSION,athlete_id=owner,dataset_version=len(records),
                        sha256=prev,records=records)
