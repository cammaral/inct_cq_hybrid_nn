import ast
import shutil
from pathlib import Path

p = Path("run.py")
source = p.read_text()
tree = ast.parse(source)

for node in ast.walk(tree):

    if not isinstance(node, ast.Call):
        continue

    if not isinstance(node.func, ast.Attribute):
        continue

    if node.func.attr != "add_argument":
        continue

    if not any(
        isinstance(a, ast.Constant)
        and a.value == "--degree"
        for a in node.args
    ):
        continue

    for kw in node.keywords:

        if kw.arg != "choices":
            continue

        old = ast.get_source_segment(source, kw.value)

        if ast.literal_eval(old) == [1, 2, 3, 4]:
            print("Grau 1 ja habilitado.")
            raise SystemExit(0)

        assert list(ast.literal_eval(old)) == [2, 3, 4]

        lines = source.encode("utf-8").splitlines(
            keepends=True
        )

        start = (
            sum(map(len, lines[:kw.value.lineno - 1]))
            + kw.value.col_offset
        )

        end = (
            sum(map(len, lines[:kw.value.end_lineno - 1]))
            + kw.value.end_col_offset
        )

        data = source.encode("utf-8")

        updated = (
            data[:start]
            + b"[1, 2, 3, 4]"
            + data[end:]
        ).decode("utf-8")

        compile(updated, str(p), "exec")

        backup = Path("run.py.before_degree1")

        if not backup.exists():
            shutil.copy2(p, backup)

        p.write_text(updated)

        print("ANTES:", old)
        print("DEPOIS: [1, 2, 3, 4]")
        print("Grau 1 habilitado.")

        raise SystemExit(0)

raise RuntimeError("Argumento --degree nao localizado.")
