"""Score saved readings with the benchmark's own program and its labels as published.

    python scripts/04_official_score.py <folder with evaluate_utils.py> small-unk-200-0 unk 200 0

The program wants the fields of a line in the order of the scanner's text, and dates cut
in the same places. So this number is lower than ours for the same readings.
"""

import importlib.util
import json
import pickle
import sys
import types

from document_reader.data import load, split
from document_reader.score import f1

folder, name, kind, size, seed = (
    sys.argv[1],
    sys.argv[2],
    sys.argv[3],
    *map(int, sys.argv[4:6]),
)
sys.modules["vrdu"] = types.ModuleType("vrdu")
for part in ("match_utils", "benchmark_utils"):
    spec = importlib.util.spec_from_file_location(f"vrdu.{part}", f"{folder}/{part}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"vrdu.{part}"] = module
    setattr(sys.modules["vrdu"], part, module)
    spec.loader.exec_module(module)
official = sys.modules["vrdu.benchmark_utils"]


class Benchmark(official.DataUtils):
    def load_dataset(self, path, base):
        import gzip

        labels = {}
        with gzip.open(path + ".gz", "rt") as lines:
            for line in map(json.loads, lines):
                labels[line["filename"]] = [
                    official.convert_list_to_tuple_for_entity_items(x) for x in line["annotations"]
                ]
        return {}, {}, labels


names = split("data/ad-buy-form", kind, size, seed)["test"]
benchmark = Benchmark("data/ad-buy-form/main")
benchmark.test_filenames = names
with open(f"results/{name}-test.pkl", "rb") as file:
    readings = pickle.load(file)


def entity(text):
    return (text, (0, 0.0, 0.0, 0.0, 0.0), [(0, 0)])


found, plain = {}, {}
for n in names:
    reading, rows = readings[n], []
    for field, value in reading.header.items():
        if value.text:
            rows.append((field, entity(value.text)))
    for item in reading.items:
        parts = sorted(item.values.items(), key=lambda x: x[1].place)
        rows.append((tuple(k for k, _ in parts), tuple(entity(v.text) for _, v in parts)))
    found[n] = rows
    plain[n] = (
        {k: v.text for k, v in reading.header.items()},
        [{k: v.text for k, v in i.values.items()} for i in reading.items],
    )


def score(names=None):
    return official.evaluate_for_target_entity_names({"results": found}, benchmark, names)["f1"]


rows = {f"official {n}": score({n}) for n in ("line_item", "flight_from", "tv_address")}
raw = load("data/ad-buy-form", repair=False)
ours = f1([raw[n] for n in names], plain)
fixed = load("data/ad-buy-form")
mended = f1([fixed[n] for n in names], plain)
rows |= {
    "official micro": score(),
    "same rules, any order of fields": ours["micro"],
    "same, with whole dates": mended["micro"],
}
with open(f"results/official-{name}.json", "w") as file:
    json.dump(rows, file, indent=1)
print(json.dumps(rows, indent=1))
