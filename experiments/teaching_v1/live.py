"""One isolated production-path run. No gold data enters the application requests."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from experiments.teaching_v1.replay import cases


def run(rows, arm, mode, same_chat, edit):
    from backend import config
    from backend.main import app, database_url

    if config.LLM_MODE != "real" or database_url != os.environ["DATABASE_URL"]:
        raise SystemExit("Real API and a dedicated temporary database required.")
    print(json.dumps(dict(engine=config.TEACHING_ENGINE, model=config.LLM_MODEL,
                          arm=arm, mode=mode, same_chat=same_chat)))

    with TestClient(app) as client:
        def create(aid):
            payload = {"memory_mode": mode, "agent_id": aid}
            chat = client.post("/api/sessions", json=payload)
            chat.raise_for_status()
            sid = chat.json()["id"]
            if chat.json()["teaching_strategy"] != arm:
                client.patch(f"/api/sessions/{sid}/teaching-strategy",
                             json={"teaching_strategy": arm}).raise_for_status()
            return sid

        def send(sid, text):
            r = client.post(f"/api/sessions/{sid}/messages", json={"message": text})
            r.raise_for_status()
            message = r.json()["assistant_message"]
            if message["teaching_strategy_snapshot"] != arm or message["memory_mode_snapshot"] != mode:
                raise RuntimeError("Unexpected condition")
            return message["content"]

        def learner(label):
            if mode != "agent":
                return None
            user = client.post("/api/agents", json={"name": label})
            user.raise_for_status()
            return user.json()["id"]

        for row in rows:
            agent = learner(row.name)
            sid = create(agent)
            ack = send(sid, row.lesson)
            result = send(sid if same_chat else create(agent), row.question)
            print(json.dumps(dict(case=row.name, ack=ack, reply=result), ensure_ascii=False))
        if edit:
            agent = learner("M2")
            sid = create(agent)
            for text in ["织机的纹样是斜格，踏板材质是松木。", "把踏板材质从松木更正为桦木。",
                         "踏板材质是什么？", "织机的纹样是什么？"]:
                print(json.dumps(dict(case="M2", message=text, reply=send(sid, text)), ensure_ascii=False))
                sid = create(agent)
            print(json.dumps(client.get(f"/api/agents/{agent}/memory").json(), ensure_ascii=False))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=["development", "validation"])
    cli.add_argument("--paid-api", required=True, action="store_true")
    cli.add_argument("--arm", choices=["a", "b", "ab"], required=True)
    cli.add_argument("--mode", choices=["session", "disabled", "agent"], required=True)
    cli.add_argument("--same-chat", action="store_true")
    cli.add_argument("--edit", action="store_true")
    cli.add_argument("--only", nargs="+")
    args = cli.parse_args()
    if args.edit and (args.mode != "agent" or args.same_chat):
        cli.error("--edit requires agent and new chats")
    data = cases(args.split)
    if args.only:
        data = [r for r in data if r.name in args.only]
        if len(data) != len(args.only):
            cli.error("Unknown or duplicate case")
    with TemporaryDirectory() as folder:
        os.environ.update(DATABASE_URL="sqlite:///"+str(Path(folder) / "run.db"),
                          MEMORY_MODE="", MEMORY_ADMIN_ENABLED="true", LOCAL_LLM_ENABLED="false")
        run(data, args.arm, args.mode, args.same_chat, args.edit)


if __name__ == "__main__":
    main()
