"""Local JSON batch importer and revision exporter for enrolled users."""
import argparse
import json
from getpass import getpass
from pathlib import Path
from .api import Memory, decode_capture
from .versioning import encode

parser = argparse.ArgumentParser()
parser.add_argument("action",choices=["import","export"])
parser.add_argument("database",type=Path)
parser.add_argument("owner")
parser.add_argument("file",type=Path)
parser.add_argument("--revision",type=int)
args = parser.parse_args()
if not args.database.is_file():
    parser.error("enroll via Memory.register first")
db = Memory(args.database)
try:
    token = getpass("Owner token: ")
    if args.action=="export":
        data = db.export(args.owner,token,args.revision)
        with args.file.open("x") as f:
            import os
            os.fchmod(f.fileno(),0o600)
            f.write(encode(data))
    else:
        user = db.bind(args.owner,token)
        batch = json.loads(args.file.read_text())
        user.ingest([decode_capture(r) for r in batch])
finally:
    db.close()
