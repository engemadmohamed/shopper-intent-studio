import nbformat as nbf, sys, json
ns = {}
for p in ["tools/nb_part1.py", "tools/nb_part2.py", "tools/nb_part3.py"]:
    exec(open(p).read(), ns)
ns4 = {}; exec(open("tools/nb_part4.py").read(), ns4)
cells = list(ns["CELLS"] + ns["CELLS2"])
for marker, text in ns4["INSERTS"]:
    idx = next((i for i, (k, s) in enumerate(cells) if k == "code" and marker in s), None)
    assert idx is not None, marker
    cells.insert(idx + 1, ("md", text))
cells += [("md", ns4["FINAL_MD"].split("## 12. Conclusion")[0]), ] + ns["CELLS3"] + [("md", "## 12. Conclusion" + ns4["FINAL_MD"].split("## 12. Conclusion")[1])]
overrides = json.load(open("tools/overrides.json")) if len(sys.argv) > 1 else {}
nb = nbf.v4.new_notebook()
for kind, src in cells:
    for k, v in overrides.items(): src = src.replace(k, v)
    nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, "Data_Mining_Project.ipynb")
print("cells:", len(nb.cells))
