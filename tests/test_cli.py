import json

import numpy as np

from fairgate.cli import main


def test_exit_codes_and_reports(tmp_path, asr, capsys):
    bad = tmp_path / "bad.csv"
    asr(rates={"US": 0.08, "UK": 0.08, "IN": 0.13}).to_csv(bad, index=False)
    good = tmp_path / "good.csv"
    asr().to_csv(good, index=False)
    common = [
        "--metric",
        "wer",
        "--groups",
        "accent",
        "--errors",
        "errors",
        "--total",
        "words",
        "--n-boot",
        "500",
    ]

    assert main(["audit", str(good), *common]) == 0
    assert main(["audit", str(bad), *common]) == 1
    assert main(["audit", str(bad), *common, "--no-fail"]) == 0
    assert main(["audit", str(bad), *common, "--max-gap", "0.2"]) == 0

    report = tmp_path / "summary.md"
    main(["audit", str(bad), *common, "--report", str(report)])
    main(["audit", str(good), *common, "--report", str(report), "--append"])
    text = report.read_text()
    assert text.count("### fairgate:") == 2 and "FAIL" in text and "PASS" in text

    out = tmp_path / "r.json"
    main(["audit", str(bad), *common, "--report", str(out)])
    assert json.loads(out.read_text())["passed"] is False

    capsys.readouterr()
    main(["audit", str(bad), *common, "--format", "json"])
    assert json.loads(capsys.readouterr().out)["metric"] == "wer"


def test_pos_label_from_command_line(tmp_path, clf):
    path = tmp_path / "clf.csv"
    df = clf(tpr={"A": 0.8, "B": 0.5})
    df.assign(
        label=np.where(df.label == 1, "yes", "no"), pred=np.where(df.pred == 1, "yes", "no")
    ).to_csv(path, index=False)
    args = [
        "audit",
        str(path),
        "--metric",
        "tpr",
        "--groups",
        "group",
        "--label",
        "label",
        "--pred",
        "pred",
    ]
    assert main([*args, "--n-boot", "500"]) == 2  # refuses to guess
    assert main([*args, "--pos-label", "yes", "--n-boot", "500"]) == 1

    ints = tmp_path / "ints.csv"
    (df.assign(label=df.label + 2, pred=df.pred + 2)).to_csv(ints, index=False)
    args[1] = str(ints)
    assert main([*args, "--pos-label", "3", "--n-boot", "500"]) == 1


def test_usage_errors(tmp_path, capsys):
    assert main(["audit", str(tmp_path / "nope.csv"), "--metric", "wer", "--groups", "a"]) == 2
    path = tmp_path / "x.csv"
    path.write_text("a,errors,words\nx,1,10\n")
    assert main(["audit", str(path), "--metric", "wer", "--groups", "a"]) == 2
    assert "errors= and total=" in capsys.readouterr().err
