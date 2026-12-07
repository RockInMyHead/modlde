"""Count archive metadata without extracting any user or personal content."""
import argparse
import json
from pathlib import Path
import sqlite3


def read(path):
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True) as db:
        stats=db.execute(
            "SELECT count(*),count(DISTINCT source),count(DISTINCT xml_sha256),"
            "sum(date IS NULL OR trim(date)=''),sum(NOT json_valid(metadata_json)) FROM documents"
        ).fetchone()
        classes=db.execute(
            "SELECT COALESCE(NULLIF(trim(json_extract(metadata_json,'$.doc_typeIPS')),''),'не указан'),"
            "count(*) FROM documents WHERE json_valid(metadata_json) GROUP BY 1 ORDER BY 2 DESC"
        ).fetchall()
        statuses=dict(db.execute("SELECT status,count(*) FROM documents GROUP BY status"))
    return dict(zip(("documents","distinct_source_urls","distinct_xml_sha256","missing_dates","bad_metadata"),stats)) | {
        "document_types":dict(classes),"statuses":statuses,"source_database":path.name,
    }


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("database",nargs="+",type=Path)
    args=cli.parse_args()
    print(json.dumps({file.name:read(file) for file in args.database},ensure_ascii=False,indent=2))
